//! Deterministic static WASM Space bundle builder (`#8662` Track B PR 22, `TVU-04`).

use serde::{Deserialize, Serialize};

/// Specification for a self-contained static WASM Space bundle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WasmBundleSpec {
    /// Machine-readable app slug (ASCII alphanumeric, `-`, `_`).
    pub app_name: String,
    /// Semver or release tag string.
    pub version: String,
    /// Relative `.wasm` filename inside the bundle (e.g. `app.wasm`).
    pub wasm_filename: String,
    /// Human-readable HTML `<title>`.
    pub title: String,
    /// When `false` (default), emits strict `'self'`-only CSP prohibiting remote origins.
    pub allow_remote_origin: bool,
}

/// One generated file in a static WASM bundle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WasmBundleFile {
    /// Bundle-relative POSIX path.
    pub rel_path: String,
    /// Deterministic file contents.
    pub bytes: Vec<u8>,
}

const WASM_MAGIC: [u8; 4] = *b"\0asm";

/// Validates `spec` fields against injection, traversal, and empty values.
pub fn validate_bundle_spec(spec: &WasmBundleSpec) -> Result<(), String> {
    if spec.app_name.is_empty()
        || !spec
            .app_name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(format!("invalid app_name: '{}'", spec.app_name));
    }
    if spec.version.trim().is_empty() || spec.version.contains('\0') {
        return Err("bundle version must be non-empty without NUL".into());
    }
    if spec.wasm_filename.is_empty()
        || !spec.wasm_filename.ends_with(".wasm")
        || spec
            .wasm_filename
            .contains(['/', '\\', ':', '\0', '"', '\'', '<', '>'])
        || spec.wasm_filename.chars().any(char::is_whitespace)
        || spec.wasm_filename.contains("..")
    {
        return Err(format!("unsafe wasm_filename: '{}'", spec.wasm_filename));
    }
    if spec.title.trim().is_empty() || spec.title.contains('\0') {
        return Err("bundle title must be non-empty without NUL".into());
    }
    Ok(())
}

/// Renders a deterministic, XSS-escaped static `index.html` with strict CSP for `spec`.
pub fn build_static_index_html(spec: &WasmBundleSpec) -> Result<String, String> {
    validate_bundle_spec(spec)?;
    let title = html_escape(&spec.title);
    let csp = if spec.allow_remote_origin {
        "default-src 'self' https:; script-src 'self' 'wasm-unsafe-eval'; object-src 'none'"
    } else {
        "default-src 'self'; connect-src 'self'; script-src 'self' 'wasm-unsafe-eval'; object-src 'none'"
    };
    Ok(format!(
        "<!doctype html>\n<html lang=\"en\">\n<head>\n\
         <meta charset=\"utf-8\">\n\
         <meta http-equiv=\"Content-Security-Policy\" content=\"{csp}\">\n\
         <title>{title}</title>\n\
         </head>\n<body>\n\
         <main id=\"apr-space\" data-app=\"{}\" data-version=\"{}\" data-wasm=\"{}\"></main>\n\
         </body>\n</html>\n",
        spec.app_name,
        html_escape(&spec.version),
        spec.wasm_filename
    ))
}

/// Assembles a sorted, deterministic static WASM bundle (`index.html`, `manifest.json`, `<wasm>`).
pub fn assemble_wasm_bundle(
    spec: &WasmBundleSpec,
    wasm_bytes: &[u8],
) -> Result<Vec<WasmBundleFile>, String> {
    validate_bundle_spec(spec)?;
    if wasm_bytes.len() < 8 || wasm_bytes[..4] != WASM_MAGIC {
        return Err("wasm_bytes missing valid WebAssembly \\0asm header".into());
    }
    let html = build_static_index_html(spec)?;
    let manifest_json = serde_json::to_vec_pretty(spec)
        .map_err(|e| format!("failed to serialize bundle manifest: {e}"))?;
    let mut files = vec![
        WasmBundleFile {
            rel_path: "index.html".into(),
            bytes: html.into_bytes(),
        },
        WasmBundleFile {
            rel_path: "manifest.json".into(),
            bytes: manifest_json,
        },
        WasmBundleFile {
            rel_path: spec.wasm_filename.clone(),
            bytes: wasm_bytes.to_vec(),
        },
    ];
    files.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
    Ok(files)
}

fn html_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(c),
        }
    }
    out
}
