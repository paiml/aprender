//! Deterministic Canvas2D/WASM terminal simulation player (`termsim_web`).
//!
//! - [`tape`]: Binary `.termtape` v1 (`TRMT\x01`) encoder and fail-closed zero-panic decoder.
//! - [`player`]: Deterministic integer-clock grid engine with dirty-frame gating, row-span
//!   batching, and 64-sample fixed ring telemetry.
//! - `dom` (`wasm32` only): Minimal `wasm-bindgen` + `web-sys` Canvas2D renderer and controls.

#[cfg(target_arch = "wasm32")]
pub mod dom;
pub mod player;
pub mod tape;

/// Generate the 2-line ES module boot loader (`termsim_boot.js`) referencing `web_js_filename`.
///
/// Rejects path traversal or non-`termsim_web` filenames fail-closed.
pub fn boot_js(web_js_filename: &str) -> Result<String, &'static str> {
    let valid_prefix = web_js_filename.starts_with("termsim_web");
    let valid_suffix = web_js_filename.as_bytes().ends_with(b".js");
    let safe_chars = web_js_filename
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'));
    if !valid_prefix || !valid_suffix || !safe_chars || web_js_filename.contains("..") {
        return Err("invalid termsim web js filename");
    }
    let mut out = String::with_capacity(web_js_filename.len() + 48);
    out.push_str("import init from './");
    out.push_str(web_js_filename);
    out.push_str("';\ninit();\n");
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boot_js_emits_two_line_module_and_rejects_bad_filenames() {
        let js = boot_js("termsim_web.0123456789abcdef.js").expect("valid filename");
        assert_eq!(js.lines().count(), 2);
        assert!(js.starts_with("import init from './termsim_web."));
        assert!(js.ends_with("init();\n"));

        assert!(boot_js("../evil.js").is_err());
        assert!(boot_js("termsim_web..js").is_err());
        assert!(boot_js("other.js").is_err());
        assert!(boot_js("termsim_web.wasm").is_err());
    }
}
