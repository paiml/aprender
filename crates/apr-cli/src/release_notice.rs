//! Newer-release notice (AC-0912). The binary reports its own version and commit
//! and, when a newer GitHub release exists, WARNS on stderr. It never refuses to run.
//!
//! Off when `APR_NO_UPDATE_CHECK` is set or stderr is not a terminal, so scripts,
//! pipes and CI never see the notice or wait on the network. The latest tag is
//! cached for 24h under the user cache dir; any failure is silent.

use std::cmp::Ordering;

/// Parse `[v]MAJOR.MINOR.PATCH[+build][-pre]` into a comparable triple.
/// Anything else (including `0.75.0+no-git`'s build suffix, which is stripped) is `None`.
pub fn parse_version(raw: &str) -> Option<(u64, u64, u64)> {
    let core = raw.trim().trim_start_matches('v');
    let core = core.split(['+', '-']).next()?;
    let mut parts = core.split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next()?.parse().ok()?;
    let patch = parts.next()?.parse().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some((major, minor, patch))
}

/// True only when both versions parse and `latest` is strictly newer than `current`.
/// An unparseable side is never "newer", so a malformed tag cannot produce a warning.
pub fn is_newer(current: &str, latest: &str) -> bool {
    match (parse_version(current), parse_version(latest)) {
        (Some(c), Some(l)) => l.cmp(&c) == Ordering::Greater,
        _ => false,
    }
}

/// The one-line warning, or `None` when no newer release is known.
pub fn notice(current: &str, latest: &str) -> Option<String> {
    is_newer(current, latest).then(|| {
        format!(
            "note: apr {current} is older than the latest release v{}; \
             update with `cargo install aprender --force`. (set APR_NO_UPDATE_CHECK=1 to silence)",
            latest.trim().trim_start_matches('v')
        )
    })
}

/// Whether the check may run at all: interactive stderr and not opted out.
pub fn enabled(stderr_is_tty: bool, opted_out: bool) -> bool {
    stderr_is_tty && !opted_out
}

const LATEST_URL: &str = "https://api.github.com/repos/paiml/aprender/releases/latest";
const CACHE_TTL_SECS: u64 = 24 * 60 * 60;

fn cache_path() -> Option<std::path::PathBuf> {
    dirs::cache_dir().map(|d| d.join("apr").join("latest-release.json"))
}

/// The cached tag when it is younger than the TTL.
fn cached_tag(now: u64) -> Option<String> {
    let text = std::fs::read_to_string(cache_path()?).ok()?;
    let doc: serde_json::Value = serde_json::from_str(&text).ok()?;
    let checked = doc.get("checked")?.as_u64()?;
    if now.saturating_sub(checked) > CACHE_TTL_SECS {
        return None;
    }
    doc.get("tag")?.as_str().map(str::to_owned)
}

fn store_tag(now: u64, tag: &str) {
    if let Some(path) = cache_path() {
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let body = serde_json::json!({ "checked": now, "tag": tag }).to_string();
        let _ = std::fs::write(path, body);
    }
}

/// Fetch the latest release tag over the network with a 2s budget. Any failure is `None`.
fn fetch_latest_tag() -> Option<String> {
    let mut resp = ureq::get(LATEST_URL)
        .config()
        .timeout_global(Some(std::time::Duration::from_secs(2)))
        .build()
        .header("User-Agent", "apr-cli")
        .header("Accept", "application/vnd.github+json")
        .call()
        .ok()?;
    let body = resp.body_mut().read_to_string().ok()?;
    let doc: serde_json::Value = serde_json::from_str(&body).ok()?;
    doc.get("tag_name")?.as_str().map(str::to_owned)
}

/// Print the newer-release warning to stderr if the check is enabled. Never fails, never exits.
pub fn warn_if_newer_release(current: &str) {
    let opted_out = std::env::var_os("APR_NO_UPDATE_CHECK").is_some();
    let stderr_tty = std::io::IsTerminal::is_terminal(&std::io::stderr());
    if !enabled(stderr_tty, opted_out) {
        return;
    }
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let latest = match cached_tag(now) {
        Some(tag) => tag,
        None => match fetch_latest_tag() {
            Some(tag) => {
                store_tag(now, &tag);
                tag
            }
            None => return,
        },
    };
    if let Some(msg) = notice(current, &latest) {
        eprintln!("{msg}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_accepts_plain_v_prefixed_and_suffixed_versions() {
        assert_eq!(parse_version("0.75.4"), Some((0, 75, 4)));
        assert_eq!(parse_version("v0.75.4"), Some((0, 75, 4)));
        assert_eq!(parse_version("0.75.4+no-git"), Some((0, 75, 4)));
        assert_eq!(parse_version("0.75.4-rc.1"), Some((0, 75, 4)));
    }

    #[test]
    fn parse_rejects_malformed_versions() {
        assert_eq!(parse_version(""), None);
        assert_eq!(parse_version("0.75"), None);
        assert_eq!(parse_version("0.75.4.1"), None);
        assert_eq!(parse_version("nightly"), None);
    }

    #[test]
    fn newer_patch_minor_and_major_are_newer() {
        assert!(is_newer("0.75.3", "v0.75.4"));
        assert!(is_newer("0.75.9", "0.76.0"));
        assert!(is_newer("0.75.9", "1.0.0"));
    }

    #[test]
    fn equal_or_older_latest_is_not_newer() {
        assert!(!is_newer("0.75.4", "v0.75.4"));
        assert!(!is_newer("0.75.4", "v0.75.3"));
        assert!(!is_newer("0.76.0", "0.75.99"));
    }

    #[test]
    fn numeric_not_lexical_comparison() {
        assert!(is_newer("0.9.0", "0.10.0"));
    }

    #[test]
    fn unparseable_side_is_never_newer() {
        assert!(!is_newer("0.75.4+no-git", "garbage"));
        assert!(!is_newer("garbage", "0.75.5"));
    }

    #[test]
    fn notice_names_both_versions_and_is_absent_when_current() {
        let msg = notice("0.75.3", "v0.75.4").expect("newer");
        assert!(msg.contains("0.75.3") && msg.contains("0.75.4"));
        assert!(msg.contains("APR_NO_UPDATE_CHECK"));
        assert!(notice("0.75.4", "v0.75.4").is_none());
    }

    #[test]
    fn enabled_only_on_interactive_stderr_without_opt_out() {
        assert!(enabled(true, false));
        assert!(!enabled(false, false));
        assert!(!enabled(true, true));
    }
}
