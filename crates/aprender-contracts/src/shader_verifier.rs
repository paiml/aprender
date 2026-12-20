//! Fail-closed Tier 1 static verifier for WGSL compute shaders (PV-ENT-11b).
//!
//! Enforces ASCII-only source (no control chars or lone CR), balanced WGSL
//! comments (including nested `/* */`), at least one `@compute` attribute,
//! at least one `@workgroup_size(x[, y[, z]])` with literal positive dimensions
//! within WebGPU guaranteed default limits (`x <= 256`, `y <= 256`, `z <= 64`,
//! `x * y * z <= 256`), and rejects WGSL `loop` and `while` statements
//! (`for` loop termination analysis is out of scope for this Tier 1 check).

/// Outcome of Tier 1 static verification over a WGSL compute shader.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderReport {
    pub passed: bool,
    pub violations: Vec<String>,
}

#[rustfmt::skip]
fn check_ascii_clean(content: &str) -> Result<(), String> {
    let b = content.as_bytes();
    for (i, &ch) in b.iter().enumerate() {
        let ok = matches!(ch, b'\t' | b'\n' | 0x20..=0x7E) || (ch == b'\r' && b.get(i + 1) == Some(&b'\n'));
        if !ok { return Err(format!("invalid byte 0x{ch:02x} at offset {i}")); }
    }
    Ok(())
}

#[rustfmt::skip]
fn is_pair(b: &[u8], i: usize, first: u8, second: u8) -> bool {
    b[i] == first && b.get(i + 1) == Some(&second)
}

#[rustfmt::skip]
fn skip_line_comment(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && b[i] != b'\n' { i += 1; }
    i
}

#[rustfmt::skip]
fn strip_wgsl_comments(content: &str) -> Result<String, String> {
    let (b, mut out, mut i, mut depth) = (content.as_bytes(), String::with_capacity(content.len()), 0usize, 0usize);
    while i < b.len() {
        if depth == 0 && is_pair(b, i, b'/', b'/') {
            i = skip_line_comment(b, i);
        } else if is_pair(b, i, b'/', b'*') {
            depth += 1; i += 2;
        } else if depth > 0 && is_pair(b, i, b'*', b'/') {
            depth -= 1; i += 2;
            if depth == 0 { out.push(' '); }
        } else {
            if depth == 0 { out.push(b[i] as char); }
            i += 1;
        }
    }
    if depth > 0 { return Err("unterminated block comment in WGSL shader".to_string()); }
    Ok(out)
}

#[rustfmt::skip]
fn is_ident_byte(ch: u8) -> bool { ch.is_ascii_alphanumeric() || ch == b'_' }

#[rustfmt::skip]
fn tokenize_wgsl(clean: &str) -> Vec<String> {
    let (mut toks, b, mut i) = (Vec::new(), clean.as_bytes(), 0);
    while i < b.len() {
        if b[i].is_ascii_whitespace() {
            i += 1;
        } else if is_ident_byte(b[i]) {
            let start = i;
            while i < b.len() && is_ident_byte(b[i]) { i += 1; }
            toks.push(clean[start..i].to_string());
        } else {
            toks.push((b[i] as char).to_string());
            i += 1;
        }
    }
    toks
}

#[rustfmt::skip]
fn parse_dim(tok: &str) -> Result<u32, String> {
    let digits = tok.strip_suffix(['u', 'i']).unwrap_or(tok);
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!("non-literal workgroup_size dim `{tok}`"));
    }
    let v: u32 = digits.parse().map_err(|_| format!("workgroup_size dim overflow `{tok}`"))?;
    if v == 0 { return Err("workgroup_size dimension must be > 0".to_string()); }
    Ok(v)
}

#[rustfmt::skip]
fn parse_dims_list(args: &[String]) -> Result<Vec<u32>, String> {
    let (mut dims, mut idx) = (Vec::new(), 0);
    while idx < args.len() {
        if args[idx] == "," { return Err("empty argument in @workgroup_size".to_string()); }
        dims.push(parse_dim(&args[idx])?);
        idx += 1;
        if idx < args.len() {
            if args[idx] != "," { return Err(format!("expected `,` in @workgroup_size, got `{}`", args[idx])); }
            idx += 1;
        }
    }
    Ok(dims)
}

#[rustfmt::skip]
fn check_workgroup_args(args: &[String]) -> Result<(), String> {
    let dims = parse_dims_list(args)?;
    if dims.is_empty() || dims.len() > 3 {
        return Err(format!("@workgroup_size requires 1..=3 dimensions, got {}", dims.len()));
    }
    let (x, y, z) = (dims[0], *dims.get(1).unwrap_or(&1), *dims.get(2).unwrap_or(&1));
    let total = x.checked_mul(y).and_then(|xy| xy.checked_mul(z));
    if x > 256 || y > 256 || z > 64 || !matches!(total, Some(t) if t <= 256) {
        return Err(format!("@workgroup_size({x}, {y}, {z}) exceeds WebGPU default limits (256, 256, 64; total <= 256)"));
    }
    Ok(())
}

#[rustfmt::skip]
fn check_workgroup_attr(toks: &[String], i: usize) -> Result<(), String> {
    if toks.get(i + 2).map(String::as_str) != Some("(") { return Err("malformed @workgroup_size missing `(`".to_string()); }
    let Some(end) = toks[i + 3..].iter().position(|t| t == ")") else { return Err("unterminated @workgroup_size(`".to_string()); };
    check_workgroup_args(&toks[i + 3..i + 3 + end])
}

#[rustfmt::skip]
fn flush_pending_compute(is_fn: bool, count: &mut usize, pending_compute: &mut bool, pending_wg: &mut bool, out: &mut Vec<String>) {
    if is_fn && *pending_compute { *count += 1; }
    if *pending_compute && !*pending_wg { out.push("@compute entry point missing `@workgroup_size(...)`".to_string()); }
    *pending_compute = false;
    *pending_wg = false;
}

#[rustfmt::skip]
fn inspect_tokens(toks: &[String]) -> Vec<String> {
    let (mut violations, mut compute_count, mut pending_compute, mut pending_wg) = (Vec::new(), 0usize, false, false);
    for i in 0..toks.len() {
        let next = toks.get(i + 1).map(String::as_str);
        if toks[i] == "@" && next == Some("compute") { pending_compute = true; }
        if toks[i] == "@" && next == Some("workgroup_size") {
            pending_wg = true;
            if let Err(e) = check_workgroup_attr(toks, i) { violations.push(e); }
        }
        if matches!(toks[i].as_str(), "fn" | ";" | "}") {
            flush_pending_compute(toks[i] == "fn", &mut compute_count, &mut pending_compute, &mut pending_wg, &mut violations);
        }
        if (toks[i] == "loop" && matches!(next, Some("{" | "@"))) || toks[i] == "while" {
            violations.push("unbounded WGSL `loop`/`while` statement is not permitted".to_string());
        }
    }
    flush_pending_compute(false, &mut compute_count, &mut pending_compute, &mut pending_wg, &mut violations);
    if compute_count == 0 { violations.push("WGSL shader must declare at least one `@compute` entry point".to_string()); }
    violations
}

/// Statically verify a WGSL compute shader artifact.
#[must_use]
#[rustfmt::skip]
pub fn verify_wgsl_shader(content: &str) -> ShaderReport {
    let clean = match check_ascii_clean(content).and_then(|()| strip_wgsl_comments(content)) {
        Ok(s) => s,
        Err(e) => return ShaderReport { passed: false, violations: vec![e] },
    };
    let violations = inspect_tokens(&tokenize_wgsl(&clean));
    ShaderReport { passed: violations.is_empty(), violations }
}

#[cfg(test)]
#[path = "shader_verifier_tests.rs"]
mod tests;
