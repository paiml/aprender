//! #5478 / FALSIFY-AUTH-001: no serve starter builds realizar's router outside
//! the Bearer gate.
//!
//! The GPU-batched, CUDA and APR/SafeTensors GPU starters need weights and a
//! device, so no unit test can send them a request. The behaviour of the gate
//! itself is proven over a model-free state in `server.rs`
//! (`gguf_router_auth_tests`, 401 without the key, 200 with it); this guard
//! proves every starter goes through that same gate, by reading the source of
//! the serve module: each `create_router_with_config(` code line must sit
//! inside an `auth::layer(` or `auth::gated(` call (within the three lines before it).

#![allow(clippy::unwrap_used, clippy::disallowed_methods)]

const NEEDLE: &str = "create_router_with_config(";
/// `gated` is `layer` with the type the one start asks for.
const GATES: [&str; 2] = ["auth::layer(", "auth::gated("];
const WINDOW: usize = 3;

fn gates(code: &str) -> bool {
    GATES.iter().any(|gate| code.contains(gate))
}

/// 1-based line numbers of `create_router_with_config(` calls in `src` that
/// are not wrapped in `auth::layer(`. Comment lines and the `use` imports are
/// not calls.
fn ungated_sites(src: &str) -> Vec<usize> {
    let lines: Vec<&str> = src.lines().collect();
    let mut out = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        let code = line.trim_start();
        if code.starts_with("//") || !code.contains(NEEDLE) {
            continue;
        }
        let start = i.saturating_sub(WINDOW);
        if !lines[start..i].iter().any(|l| gates(l)) {
            out.push(i + 1);
        }
    }
    out
}

/// The case table: the detector must flag a bare build and pass a gated one,
/// or its green over the real tree means nothing.
#[test]
fn ungated_sites_case_table() {
    let cases: &[(&str, &str, usize)] = &[
        ("bare let", "let app = create_router_with_config(state, cfg);", 1),
        (
            "bare full path",
            "let r = realizar::api::create_router_with_config(s, c);",
            1,
        ),
        (
            "gated helper",
            "super::auth::layer(\n    gate,\n    realizar::api::create_router_with_config(s, c),\n)",
            0,
        ),
        ("comment", "// built straight from `create_router_with_config(`", 0),
        (
            "use import",
            "use realizar::api::{create_router_with_config, AppState};",
            0,
        ),
        (
            "gate too far away",
            "auth::layer(\n1\n2\n3\nlet a = create_router_with_config(s, c);",
            1,
        ),
    ];
    for (name, src, want) in cases {
        assert_eq!(ungated_sites(src).len(), *want, "case `{name}`: {src}");
    }
}

#[test]
fn every_serve_router_is_built_behind_the_auth_gate() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/src/commands/serve");
    let mut scanned = 0usize;
    let mut found_gated_call = false;
    let mut bad = Vec::new();
    for entry in std::fs::read_dir(dir).expect("read serve dir") {
        let path = entry.expect("dir entry").path();
        // This file names the needle in its own case table.
        if path.extension().and_then(|e| e.to_str()) != Some("rs")
            || path.file_name().and_then(|n| n.to_str()) == Some("tests_router_auth_5478.rs")
        {
            continue;
        }
        let src = std::fs::read_to_string(&path).expect("read source");
        scanned += 1;
        found_gated_call |= src.contains(NEEDLE) && gates(&src);
        for line in ungated_sites(&src) {
            bad.push(format!("{}:{line}", path.display()));
        }
    }
    // Refuse to pass vacuously: the scan must have read the module and seen
    // at least the gated helper.
    assert!(scanned > 10, "scanned only {scanned} files in {dir}");
    assert!(
        found_gated_call,
        "no gated create_router_with_config call found"
    );
    assert!(
        bad.is_empty(),
        "realizar router built without auth::layer (FALSIFY-AUTH-001, #5478):\n{}",
        bad.join("\n")
    );
}

fn update_brace_depth(text: &str, depth: &mut usize) {
    for ch in text.chars() {
        if ch == '{' {
            *depth += 1;
        } else if ch == '}' {
            *depth = depth.saturating_sub(1);
        }
    }
}

/// Returns non-`#[cfg(test)]` lines paired with their 1-based line numbers.
fn shipping_lines(src: &str) -> Vec<(usize, &str)> {
    let mut out = Vec::new();
    let mut pending_cfg_test = false;
    let mut skip_depth: usize = 0;
    for (idx, line) in src.lines().enumerate() {
        let trimmed = line.trim_start();
        if skip_depth > 0 {
            update_brace_depth(line, &mut skip_depth);
            continue;
        }
        if pending_cfg_test {
            if let Some((_, rest)) = line.split_once('{') {
                pending_cfg_test = false;
                skip_depth = 1;
                update_brace_depth(rest, &mut skip_depth);
            } else if trimmed.ends_with(';') {
                pending_cfg_test = false;
            }
            continue;
        }
        if trimmed.starts_with("#[cfg(test)]") || trimmed.starts_with("#[cfg(all(test,") {
            pending_cfg_test = true;
            continue;
        }
        out.push((idx + 1, line));
    }
    out
}

fn is_env_bypass(code: &str) -> bool {
    code.contains("AuthGate::from_env(")
        || code.contains("AuthGate::try_from_env(")
        || code.contains("from_config_and_env(None)")
        || code.contains("try_from_config_and_env(None)")
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GatedHelper {
    None,
    Gguf,
    SafeTensors,
    Wgpu,
}

fn match_helper_decl(code: &str) -> Option<GatedHelper> {
    if code.starts_with("fn build_gguf_router_from_config(") {
        Some(GatedHelper::Gguf)
    } else if code.starts_with("pub(crate) fn gated_safetensors_app")
        || code.starts_with("fn gated_safetensors_app")
    {
        Some(GatedHelper::SafeTensors)
    } else if code.starts_with("fn gated_wgpu_router(")
        || code.starts_with("pub(crate) fn gated_wgpu_router(")
    {
        Some(GatedHelper::Wgpu)
    } else {
        None
    }
}

struct HelperScope {
    kind: GatedHelper,
    depth: usize,
    start_line: usize,
    saw_config_gate: bool,
    saw_auth_layer: bool,
}

impl HelperScope {
    fn new() -> Self {
        Self {
            kind: GatedHelper::None,
            depth: 0,
            start_line: 0,
            saw_config_gate: false,
            saw_auth_layer: false,
        }
    }

    fn record_body(&mut self, body: &str) {
        if body.contains("try_from_config_and_env(config.api_key") {
            self.saw_config_gate = true;
        }
        if gates(body) {
            self.saw_auth_layer = true;
        }
    }

    fn check_on_close(&self, out: &mut Vec<usize>) {
        let needs_layer = matches!(self.kind, GatedHelper::SafeTensors | GatedHelper::Wgpu);
        if !self.saw_config_gate || (needs_layer && !self.saw_auth_layer) {
            out.push(self.start_line);
        }
    }

    fn advance(&mut self, code: &str, line: &str, lineno: usize, out: &mut Vec<usize>) -> bool {
        if self.kind != GatedHelper::None {
            self.record_body(code);
            update_brace_depth(line, &mut self.depth);
            if self.depth == 0 && line.contains('}') {
                self.check_on_close(out);
                self.kind = GatedHelper::None;
            }
            return false;
        }
        if let Some(kind) = match_helper_decl(code) {
            self.kind = kind;
            self.depth = 0;
            self.start_line = lineno;
            self.saw_config_gate = false;
            self.saw_auth_layer = false;
            if let Some((_, body)) = code.split_once('{') {
                self.record_body(body);
            }
            update_brace_depth(line, &mut self.depth);
            if self.depth == 0 && line.contains('}') {
                self.check_on_close(out);
                self.kind = GatedHelper::None;
            }
            return true;
        }
        false
    }
}

/// For `fn ` / `pub ` declarations, skips the signature but still inspects any
/// inline body after `{` so one-line functions like `pub fn x() { AuthGate::from_env() }`
/// cannot bypass the scan.
fn checkable_code(code: &str) -> Option<&str> {
    if code.starts_with("//") {
        return None;
    }
    if code.starts_with("fn ") || code.starts_with("pub ") || code.starts_with("pub(") {
        return code.split_once('{').map(|(_, body)| body);
    }
    Some(code)
}

fn is_bare_router_call(code: &str, helper: GatedHelper) -> bool {
    let bare_gguf = helper != GatedHelper::Gguf
        && code.contains("build_gguf_router(")
        && !code.contains("build_gguf_router_from_config(");
    let bare_st = helper != GatedHelper::SafeTensors
        && code.contains("safetensors_app(")
        && !code.contains("gated_safetensors_app(");
    let bare_wgpu = helper != GatedHelper::Wgpu && code.contains("build_wgpu_router(");
    bare_gguf || bare_st || bare_wgpu
}

/// 1-based line numbers of non-test, non-comment calls that bypass `config.api_key`
/// (`AuthGate::from_env(`, `AuthGate::try_from_env(`, `from_config_and_env(None)`,
/// `try_from_config_and_env(None)`), call bare `build_gguf_router(` / `safetensors_app(` /
/// `build_wgpu_router(` outside their dedicated config-aware gated helpers
/// (`build_gguf_router_from_config`, `gated_safetensors_app`, `gated_wgpu_router`),
/// or define one of those helpers without `try_from_config_and_env(config.api_key`
/// (and `auth::layer(` for SafeTensors/WGPU).
fn unthreaded_api_key_sites(src: &str) -> Vec<usize> {
    let lines = shipping_lines(src);
    let mut out = Vec::new();
    let mut scope = HelperScope::new();
    for &(lineno, line) in &lines {
        let code = line.trim_start();
        if scope.advance(code, line, lineno, &mut out) {
            continue;
        }
        let Some(body) = checkable_code(code) else {
            continue;
        };
        if is_env_bypass(body) || is_bare_router_call(body, scope.kind) {
            out.push(lineno);
        }
    }
    out
}

#[test]
fn unthreaded_api_key_sites_case_table() {
    let cases: &[(&str, &str, usize)] = &[
        (
            "bypass from_env",
            "let g = super::auth::AuthGate::from_env();",
            1,
        ),
        (
            "bypass try_from_env",
            "let g = super::auth::AuthGate::try_from_env()?;",
            1,
        ),
        (
            "bypass from_config_and_env(None)",
            "let g = super::auth::AuthGate::from_config_and_env(None);",
            1,
        ),
        (
            "bypass try_from_config_and_env(None)",
            "let g = super::auth::AuthGate::try_from_config_and_env(None)?;",
            1,
        ),
        (
            "one-line pub fn bypass",
            "pub fn x() -> AuthGate { AuthGate::from_env() }",
            1,
        ),
        (
            "bare safetensors_app",
            "let app = safetensors_app(info, false, state, path);",
            1,
        ),
        (
            "bare safetensors_app after unrelated auth::layer (no proximity bypass)",
            "let _ = super::auth::layer(other_gate, other_router);\nlet app = safetensors_app(info, false, state, path);",
            1,
        ),
        (
            "bare build_wgpu_router",
            "run_wgpu_server(build_wgpu_router(state), config)?;",
            1,
        ),
        (
            "bare build_wgpu_router after unrelated auth::layer (no proximity bypass)",
            "let _ = super::auth::layer(other_gate, other_router);\nrun_wgpu_server(build_wgpu_router(state), config)?;",
            1,
        ),
        (
            "bare build_gguf_router with disabled gate",
            "let app = build_gguf_router(state, config, AuthGate::disabled());",
            1,
        ),
        (
            "bare build_gguf_router followed by unrelated config gate (no proximity bypass)",
            "let bad = build_gguf_router(state, config, AuthGate::disabled());\nlet g = AuthGate::from_config_and_env(config.api_key.as_deref());",
            1,
        ),
        (
            "build_gguf_router inside config helper",
            "fn build_gguf_router_from_config(state: AppState, config: &ServerConfig) -> Result<Router> {\n    let gate = super::auth::AuthGate::try_from_config_and_env(config.api_key.as_deref())?;\n    Ok(build_gguf_router(state, config, gate))\n}",
            0,
        ),
        (
            "gated safetensors_app helper call",
            "let app = gated_safetensors_app(info, false, state, path, config)?;",
            0,
        ),
        (
            "safetensors_app inside gated_safetensors_app helper",
            "pub(crate) fn gated_safetensors_app<I>(info: I, config: &ServerConfig) -> Result<Router> {\n    let gate = AuthGate::try_from_config_and_env(config.api_key.as_deref())?;\n    Ok(super::auth::layer(gate, safetensors_app(info, false, state, path)))\n}",
            0,
        ),
        (
            "build_wgpu_router inside gated_wgpu_router helper",
            "fn gated_wgpu_router(state: Arc<WgpuInferenceState>, config: &ServerConfig) -> Result<Router> {\n    let gate = AuthGate::try_from_config_and_env(config.api_key.as_deref())?;\n    Ok(super::auth::layer(gate, build_wgpu_router(state)))\n}",
            0,
        ),
        (
            "gated_wgpu_router missing auth::layer must be flagged",
            "fn gated_wgpu_router(state: Arc<WgpuInferenceState>, config: &ServerConfig) -> Result<Router> {\n    let _gate = AuthGate::try_from_config_and_env(config.api_key.as_deref())?;\n    Ok(build_wgpu_router(state))\n}",
            1,
        ),
        (
            "bare build_wgpu_router after one-line gated_wgpu_router helper (no scope leak)",
            "pub(crate) fn gated_wgpu_router(s: S, c: &C) -> Result<R> { let g = AuthGate::try_from_config_and_env(config.api_key.as_deref())?; Ok(super::auth::layer(g, build_wgpu_router(s))) }\nrun_wgpu_server(build_wgpu_router(state), config)?;",
            1,
        ),
        (
            "cfg(test) fixture ignored",
            "#[cfg(test)]\nmod t {\n    fn f() { let _ = build_gguf_router(s, c, AuthGate::disabled()); }\n}\nlet ok = build_gguf_router_from_config(s, c);",
            0,
        ),
        (
            "comment",
            "// previously used AuthGate::from_env() on safetensors_app(",
            0,
        ),
    ];
    for (name, src, want) in cases {
        assert_eq!(
            unthreaded_api_key_sites(src).len(),
            *want,
            "case `{name}`: {src}"
        );
    }
}

/// Counts non-comment, non-definition call sites of `needle` in shipping code.
fn count_shipping_calls(src: &str, needle: &str) -> usize {
    shipping_lines(src)
        .into_iter()
        .filter(|(_, line)| {
            let code = line.trim_start();
            !code.starts_with("//")
                && !code.starts_with("fn ")
                && !code.starts_with("pub")
                && code.contains(needle)
        })
        .count()
}

/// FX-14: prove every serve startup path threads `config.api_key` (no `from_env()` or
/// `from_config_and_env(None)` bypasses, no bare `build_gguf_router` / `safetensors_app` /
/// `build_wgpu_router` calls) and actually invokes the shared config-aware builders.
#[test]
fn every_serve_startup_site_threads_config_api_key() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/src/commands/serve");
    let mut scanned = 0usize;
    let mut gguf_helper_calls = 0usize;
    let mut st_helper_calls = 0usize;
    let mut wgpu_helper_calls = 0usize;
    let mut config_gate_calls = 0usize;
    let mut bad = Vec::new();
    for entry in std::fs::read_dir(dir).expect("read serve dir") {
        let path = entry.expect("dir entry").path();
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if path.extension().and_then(|e| e.to_str()) != Some("rs")
            || name == "auth.rs"
            || name.starts_with("tests")
        {
            continue;
        }
        let src = std::fs::read_to_string(&path).expect("read source");
        scanned += 1;
        gguf_helper_calls += count_shipping_calls(&src, "build_gguf_router_from_config(");
        st_helper_calls += count_shipping_calls(&src, "gated_safetensors_app(");
        wgpu_helper_calls += count_shipping_calls(&src, "gated_wgpu_router(");
        config_gate_calls += count_shipping_calls(&src, "from_config_and_env(config.api_key");
        for line in unthreaded_api_key_sites(&src) {
            bad.push(format!("{}:{line}", path.display()));
        }
    }
    assert!(scanned > 5, "scanned only {scanned} non-test serve files");
    assert!(
        gguf_helper_calls >= 6,
        "expected >=6 build_gguf_router_from_config call sites, found {gguf_helper_calls}"
    );
    assert!(
        st_helper_calls >= 2,
        "expected >=2 gated_safetensors_app call sites, found {st_helper_calls}"
    );
    assert!(
        wgpu_helper_calls >= 1,
        "expected >=1 gated_wgpu_router call site, found {wgpu_helper_calls}"
    );
    assert!(
        config_gate_calls >= 4,
        "expected >=4 from_config_and_env(config.api_key...) sites, found {config_gate_calls}"
    );
    assert!(
        bad.is_empty(),
        "serve startup site bypasses config.api_key or auth::layer (FX-14):\n{}",
        bad.join("\n")
    );
}

/// 1-based line numbers of shipping code that gives a router to a socket itself. Only
/// `auth.rs` does, in `serve`, which takes an `auth::Gated` and nothing else.
fn own_serve_sites(src: &str) -> Vec<usize> {
    shipping_lines(src)
        .into_iter()
        .filter(|(_, line)| {
            let code = line.trim_start();
            !code.starts_with("//")
                && (code.contains("axum::serve")
                    || (code.starts_with("use axum::{") && code.contains("serve")))
        })
        .map(|(lineno, _)| lineno)
        .collect()
}

#[test]
fn own_serve_sites_case_table() {
    let cases: &[(&str, &str, usize)] = &[
        ("a call", "axum::serve(listener, app).await", 1),
        ("an import", "use axum::serve;", 1),
        ("an import in a list", "use axum::{routing::get, serve};", 1),
        ("comment", "// axum::serve(listener, app)", 0),
        (
            "the one start",
            "super::auth::serve(listener, app, stop())",
            0,
        ),
    ];
    for (name, src, want) in cases {
        assert_eq!(own_serve_sites(src).len(), *want, "case `{name}`: {src}");
    }
}

#[test]
fn only_auth_rs_gives_a_router_to_a_socket() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/src/commands/serve");
    let mut in_auth = 0usize;
    let mut bad = Vec::new();
    for entry in std::fs::read_dir(dir).expect("read serve dir") {
        let path = entry.expect("dir entry").path();
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if path.extension().and_then(|e| e.to_str()) != Some("rs") || name.starts_with("tests") {
            continue;
        }
        let src = std::fs::read_to_string(&path).expect("read source");
        let sites = own_serve_sites(&src);
        if name == "auth.rs" {
            in_auth += sites.len();
        } else {
            bad.extend(
                sites
                    .iter()
                    .map(|line| format!("{}:{line}", path.display())),
            );
        }
    }
    assert_eq!(in_auth, 1, "auth.rs starts a server in one place");
    assert!(
        bad.is_empty(),
        "a server is started outside auth::serve:\n{}",
        bad.join("\n")
    );
}
