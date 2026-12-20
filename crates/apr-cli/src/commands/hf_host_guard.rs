//! Strict exact HuggingFace host allowlist for bearer token attachment (FUJ-05a2a).

const ALLOWED_HF_HOSTS: &[&str] = &[
    "huggingface.co",
    "cdn-lfs.huggingface.co",
    "cdn-lfs-us-1.huggingface.co",
    "cdn-lfs-eu-1.huggingface.co",
];

/// True only for HTTPS URLs whose exact host is in `ALLOWED_HF_HOSTS` (no userinfo or backslash).
pub(crate) fn is_huggingface_host(url: &str) -> bool {
    let Some(auth) = url
        .strip_prefix("https://")
        .and_then(|r| r.split(['/', '?', '#']).next())
    else {
        return false;
    };
    if auth.contains('@') || auth.contains('\\') {
        return false;
    }
    let host = match auth.split_once(':') {
        Some((h, "443")) => h,
        Some(_) => return false,
        None => auth,
    };
    ALLOWED_HF_HOSTS
        .iter()
        .any(|allowed| host.eq_ignore_ascii_case(allowed))
}

/// Return `Some("Bearer <token>")` iff `token` is non-empty and `url` targets an allowed HF host.
pub(crate) fn hf_bearer_header(url: &str, token: Option<&str>) -> Option<String> {
    token
        .map(str::trim)
        .filter(|t| !t.is_empty() && is_huggingface_host(url))
        .map(|t| format!("Bearer {t}"))
}

#[cfg(test)]
#[path = "hf_host_guard_tests.rs"]
mod tests;
