//! `pv hw-matrix-verify [--expected-sha <40-hex>] <receipt.json>` (HW-MATRIX-PARITY-001 PR 1).
use crate::contract_walk::GateRejected;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

pub const SCHEMA_VERSION: &str = "hw-matrix-parity-v1";
pub const MAX_TPS_100: u64 = 1_000_000_000;
type VerifyResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BrickEntry {
    name: String,
    ms_per_tok: f64,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BrickProfile {
    source: String,
    derived: bool,
    bricks: Vec<BrickEntry>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct HwMatrixCell {
    host: String,
    model: String,
    mode: String,
    device: String,
    correctness: String,
    fell_back: bool,
    apr_tps_100: u64,
    llama_tps_100: u64,
    status: String,
    brick_profile: BrickProfile,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct HwMatrixReceipt {
    schema_version: String,
    git_sha: String,
    cells: Vec<HwMatrixCell>,
}

fn rej(m: impl Into<String>) -> Box<dyn std::error::Error> {
    Box::new(GateRejected(m.into()))
}
fn ok(c: bool, m: impl Into<String>) -> VerifyResult {
    c.then_some(()).ok_or_else(|| rej(m))
}
fn hex_ok(s: &str, n: usize) -> bool {
    s.len() == n && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}
fn sha256_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(64);
    for b in Sha256::digest(bytes) {
        let _ = write!(s, "{b:02x}");
    }
    s
}
fn seal_path_for(p: &Path) -> PathBuf {
    let mut os = p.as_os_str().to_os_string();
    os.push(".sha256");
    PathBuf::from(os)
}
fn read_regular(p: &Path, k: &str) -> VerifyResult<Vec<u8>> {
    let m = std::fs::symlink_metadata(p).map_err(|e| rej(format!("missing {k}: {e}")))?;
    ok(
        m.file_type().is_file(),
        format!("non-regular or symlinked {k}"),
    )?;
    std::fs::read(p).map_err(|e| rej(format!("read {k}: {e}")))
}
fn parse_seal<'a>(text: &'a str, want_name: &str) -> VerifyResult<&'a str> {
    let line = text.strip_suffix('\n').unwrap_or(text);
    ok(
        !line.is_empty() && !line.contains(['\n', '\r']),
        "seal must be exactly 1 line",
    )?;
    if hex_ok(line, 64) {
        return Ok(line);
    }
    let (h, rest) = line
        .split_once([' ', '\t'])
        .ok_or_else(|| rej("malformed seal"))?;
    let rest = rest.trim_start_matches([' ', '\t']);
    let name = rest.strip_prefix('*').unwrap_or(rest);
    ok(
        hex_ok(h, 64) && !name.is_empty() && !name.contains([' ', '\t']),
        "malformed seal",
    )?;
    ok(
        name == want_name,
        format!("seal filename \"{name}\" != \"{want_name}\""),
    )?;
    Ok(h)
}
fn validate_cell(c: &HwMatrixCell) -> VerifyResult {
    let t = |v: u64| v > 0 && v <= MAX_TPS_100;
    let (bp, s) = (&c.brick_profile, c.status.as_str());
    ok(
        !c.host.is_empty() && !c.model.is_empty(),
        "cell host and model must be non-empty",
    )?;
    ok(matches!(c.mode.as_str(), "run" | "serve"), "invalid mode")?;
    ok(
        matches!(c.device.as_str(), "cuda" | "cpu"),
        "invalid device",
    )?;
    ok(
        c.correctness == "ok" && !c.fell_back,
        "cell failed correctness or fell back",
    )?;
    ok(
        t(c.apr_tps_100) && t(c.llama_tps_100) && c.apr_tps_100 >= c.llama_tps_100,
        "throughput",
    )?;
    let stretch_ok = c.apr_tps_100 * 4 >= c.llama_tps_100 * 5;
    ok(
        s == "PASS" || (s == "STRETCH_PASS" && stretch_ok),
        "invalid status or STRETCH_PASS",
    )?;
    ok(
        bp.source == "apr_profile_json" && !bp.derived && !bp.bricks.is_empty(),
        "brick_profile",
    )?;
    let bad = |b: &BrickEntry| b.name.is_empty() || !b.ms_per_tok.is_finite() || b.ms_per_tok < 0.0;
    ok(!bp.bricks.iter().any(bad), "invalid brick entry")
}
/// Verify a sealed `hw-matrix-parity-v1` receipt and write the summary line to `w`.
pub fn run_with_writer(p: &Path, exp: Option<&str>, w: &mut dyn std::io::Write) -> VerifyResult {
    if let Some(e) = exp {
        ok(hex_ok(e, 40), format!("malformed --expected-sha \"{e}\""))?;
    }
    let raw = read_regular(p, "receipt")?;
    let seal = String::from_utf8(read_regular(&seal_path_for(p), "seal")?)
        .map_err(|e| rej(format!("seal not UTF-8: {e}")))?;
    let name = p
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| rej("non-UTF-8 filename"))?;
    let want = parse_seal(&seal, name)?;
    let got = sha256_hex(&raw);
    ok(got == want, format!("sha256 mismatch ({got} != {want})"))?;
    let r: HwMatrixReceipt = serde_json::from_slice(&raw)
        .map_err(|e| rej(format!("invalid {SCHEMA_VERSION} JSON: {e}")))?;
    ok(r.schema_version == SCHEMA_VERSION, "wrong schema_version")?;
    ok(hex_ok(&r.git_sha, 40), "malformed git_sha")?;
    if let Some(e) = exp {
        ok(
            r.git_sha == e,
            format!("git_sha mismatch ({} != {e})", r.git_sha),
        )?;
    }
    ok(
        !r.cells.is_empty(),
        "cells must be non-empty (anti-vacuity)",
    )?;
    let mut seen = HashSet::with_capacity(r.cells.len());
    let mut stretch = 0usize;
    for c in &r.cells {
        ok(
            seen.insert((c.host.as_str(), c.model.as_str(), c.mode.as_str())),
            "duplicate cell",
        )?;
        validate_cell(c)?;
        stretch += usize::from(c.apr_tps_100 * 4 >= c.llama_tps_100 * 5);
    }
    let n = r.cells.len();
    writeln!(
        w,
        "PASS: hw-matrix-parity ({n} cells, {stretch}/{n} STRETCH_PASS, sha={})",
        r.git_sha
    )?;
    Ok(())
}
pub fn run(p: &Path, exp: Option<&str>) -> VerifyResult {
    run_with_writer(p, exp, &mut std::io::stdout())
}
#[cfg(test)]
#[path = "hw_matrix_tests.rs"]
mod tests;
