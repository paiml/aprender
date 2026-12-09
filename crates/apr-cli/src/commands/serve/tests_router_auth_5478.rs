//! #5478 / FALSIFY-AUTH-001: no serve starter builds realizar's router outside
//! the Bearer gate.
//!
//! The GPU-batched, CUDA and APR/SafeTensors GPU starters need weights and a
//! device, so no unit test can send them a request. The behaviour of the gate
//! itself is proven over a model-free state in `server.rs`
//! (`gguf_router_auth_tests`, 401 without the key, 200 with it); this guard
//! proves every starter goes through that same gate, by reading the source of
//! the serve module: each `create_router_with_config(` code line must sit
//! inside an `auth::layer(` call (within the three lines before it).

#![allow(clippy::unwrap_used, clippy::disallowed_methods)]

const NEEDLE: &str = "create_router_with_config(";
const GATE: &str = "auth::layer(";
const WINDOW: usize = 3;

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
        if !lines[start..i].iter().any(|l| l.contains(GATE)) {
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
        found_gated_call |= src.contains(NEEDLE) && src.contains(GATE);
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

fn advance_gguf_helper_scope(
    code: &str,
    line: &str,
    in_helper: &mut bool,
    depth: &mut usize,
) -> bool {
    if *in_helper {
        update_brace_depth(line, depth);
        if *depth == 0 && line.contains('}') {
            *in_helper = false;
        }
        return false;
    }
    if code.starts_with("fn build_gguf_router_from_config(") {
        *in_helper = true;
        *depth = 0;
        update_brace_depth(line, depth);
        return true;
    }
    false
}

fn is_ungated_st_or_wgpu(lines: &[(usize, &str)], i: usize, code: &str) -> bool {
    let is_target = (code.contains("safetensors_app(") && !code.contains("gated_safetensors_app("))
        || code.contains("build_wgpu_router(");
    if !is_target {
        return false;
    }
    let start = i.saturating_sub(WINDOW);
    !lines[start..=i].iter().any(|(_, l)| l.contains(GATE))
}

fn is_bare_gguf_router_call(code: &str, in_gguf_helper: bool) -> bool {
    !in_gguf_helper
        && code.contains("build_gguf_router(")
        && !code.contains("build_gguf_router_from_config(")
}

/// 1-based line numbers of non-test, non-comment calls that bypass `config.api_key`
/// (`AuthGate::from_env(`, `AuthGate::try_from_env(`, `from_config_and_env(None)`,
/// `try_from_config_and_env(None)`), call `safetensors_app(` / `build_wgpu_router(`
/// outside `auth::layer(`, or call bare `build_gguf_router(` outside
/// `fn build_gguf_router_from_config`.
fn unthreaded_api_key_sites(src: &str) -> Vec<usize> {
    let lines = shipping_lines(src);
    let mut out = Vec::new();
    let mut in_gguf_helper = false;
    let mut gguf_helper_depth: usize = 0;
    for (i, &(lineno, line)) in lines.iter().enumerate() {
        let code = line.trim_start();
        if advance_gguf_helper_scope(code, line, &mut in_gguf_helper, &mut gguf_helper_depth)
            || code.starts_with("//")
            || code.starts_with("fn ")
            || code.starts_with("pub")
        {
            continue;
        }
        if is_env_bypass(code)
            || is_ungated_st_or_wgpu(&lines, i, code)
            || is_bare_gguf_router_call(code, in_gguf_helper)
        {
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
            "bare safetensors_app",
            "let app = safetensors_app(info, false, state, path);",
            1,
        ),
        (
            "bare build_wgpu_router",
            "run_wgpu_server(build_wgpu_router(state), config)?;",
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
            "fn build_gguf_router_from_config(state: AppState, config: &ServerConfig) -> Router {\n    build_gguf_router(\n        state,\n        config,\n        super::auth::AuthGate::from_config_and_env(config.api_key.as_deref()),\n    )\n}",
            0,
        ),
        (
            "gated safetensors_app helper call",
            "let app = gated_safetensors_app(info, false, state, path, config)?;",
            0,
        ),
        (
            "gated safetensors_app",
            "super::auth::layer(\n    auth_gate,\n    safetensors_app(info, false, state, path),\n)",
            0,
        ),
        (
            "gated wgpu router",
            "Ok(super::auth::layer(auth_gate, build_wgpu_router(state)))",
            0,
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
