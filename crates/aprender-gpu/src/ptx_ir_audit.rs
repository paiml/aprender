//! Pure-Rust PTX-IR audit runner and SHA-256 receipt emitter (`PV-PTX-LEAN-SYNERGY-001` PR 3b).
//! Always compiled in default CI with zero CUDA/GPU requirement.

use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

pub const MIN_KERNELS_REQUIRED: usize = 6;
pub const MAX_SHARED_MEM_BYTES: usize = 49_152;
pub const MAX_THREADS_PER_BLOCK: u32 = 1024;
pub const SCHEMA_VERSION: &str = "ptx-ir-audit-v1";

#[derive(Debug, Clone, Copy)]
#[rustfmt::skip]
pub struct PtxAuditInput<'a> {
    pub name: &'a str, pub contract_id: &'a str, pub equation: &'a str, pub ptx: &'a str,
    pub grid: (u32, u32, u32), pub block: (u32, u32, u32), pub shared_mem_bytes: usize, pub target_sm: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[rustfmt::skip]
pub struct PtxKernelAudit {
    pub name: String, pub contract_id: String, pub equation: String,
    pub target_present: bool, pub barrier_safe: bool, pub tile_valid: bool, pub launch_bounds_valid: bool,
    pub ptx_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[rustfmt::skip]
pub struct PtxIrAuditReceipt {
    pub schema_version: &'static str, pub min_kernels_required: usize,
    pub audited_count: usize, pub failed_count: usize, pub passed: bool,
    pub kernels: Vec<PtxKernelAudit>, pub receipt_sha256: String,
}

#[rustfmt::skip]
fn sha256_hex(bytes: &[u8]) -> String { Sha256::digest(bytes).iter().fold(String::with_capacity(64), |mut s, b| { let _ = write!(s, "{b:02x}"); s }) }
#[rustfmt::skip]
fn valid_id(s: &str) -> bool { !s.is_empty() && !s.chars().any(|c| c == '"' || c == '\\' || c.is_control()) }
#[rustfmt::skip]
fn check_target(ptx: &str, target_sm: u32) -> bool {
    let want = format!(".target sm_{target_sm}");
    let (mut ver, mut addr64, mut targets, mut matched) = (false, false, 0usize, false);
    for l in ptx.lines().map(str::trim) {
        ver |= l.starts_with(".version "); addr64 |= l == ".address_size 64";
        if l.starts_with(".target ") { targets += 1; matched |= l == want; }
    }
    ver && addr64 && targets == 1 && matched
}
#[rustfmt::skip]
fn strip_comments(ptx: &str) -> String {
    let (mut out, mut rem) = (String::with_capacity(ptx.len()), ptx);
    while !rem.is_empty() {
        match (rem.find("//"), rem.find("/*")) {
            (Some(a), b) if b.is_none_or(|b| a < b) => { out.push_str(&rem[..a]); rem = rem[a + 2..].split_once('\n').map_or("", |(_, r)| { out.push('\n'); r }); }
            (_, Some(b)) => { out.push_str(&rem[..b]); out.push(' '); rem = rem[b + 2..].split_once("*/").map_or("", |(_, r)| r); }
            _ => { out.push_str(rem); break; }
        }
    }
    out
}
#[rustfmt::skip]
fn parse_piece<'a>(piece: &'a str, stmts: &mut Vec<Vec<&'a str>>, labels: &mut HashMap<&'a str, usize>) {
    let mut rest = piece.trim();
    while let Some((lbl, after)) = rest.split_once(':') {
        let lbl = lbl.trim();
        if !lbl.is_empty() && !lbl.contains(char::is_whitespace) { labels.insert(lbl, stmts.len()); }
        rest = after.trim();
    }
    let mut it = rest.split_whitespace();
    if let Some(first) = it.next() {
        let mut toks = Vec::new();
        if !first.starts_with('@') { toks.push(first); }
        toks.extend(it);
        if !toks.is_empty() { stmts.push(toks); }
    }
}
#[rustfmt::skip]
fn parse_stmts(ptx: &str) -> (Vec<Vec<&str>>, HashMap<&str, usize>) {
    let (mut stmts, mut labels) = (Vec::new(), HashMap::new());
    for line in ptx.lines() { for piece in line.split(';') { parse_piece(piece, &mut stmts, &mut labels); } }
    (stmts, labels)
}
#[rustfmt::skip]
fn is_barrier_op(op: &str) -> bool { matches!(op, "bar.sync" | "bar.arrive" | "bar.warp.sync" | "bar.cta.sync" | "bar.cta.arrive" | "barrier.sync" | "barrier.sync.aligned" | "barrier.cta.sync" | "barrier.cta.sync.aligned" | "barrier.cta.arrive" | "barrier.cta.arrive.aligned") || op.starts_with("bar.red.") || op.starts_with("barrier.cluster.") }
#[rustfmt::skip]
fn bra_target<'a>(toks: &[&'a str]) -> Option<&'a str> { matches!(*toks.first()?, "bra" | "bra.uni").then(|| toks.get(1).copied()).flatten() }
#[rustfmt::skip]
fn loop_has_early_exit(stmts: &[Vec<&str>], labels: &HashMap<&str, usize>, hdr: usize, back: usize) -> bool {
    let Some(last_bar) = (hdr..=back).rfind(|&i| stmts[i].first().is_some_and(|op| is_barrier_op(op))) else { return false; };
    stmts[hdr..last_bar].iter().any(|t| t.first().is_some_and(|op| matches!(*op, "ret" | "ret.uni" | "exit") || op.starts_with("brx.")) || bra_target(t).is_some_and(|dst| labels.get(dst).is_none_or(|&p| p < hdr || p > back)))
}
#[rustfmt::skip]
fn check_barrier(ptx: &str) -> bool {
    let clean = strip_comments(ptx);
    let (stmts, labels) = parse_stmts(&clean);
    let has_bar = stmts.iter().any(|t| t.first().is_some_and(|op| is_barrier_op(op)));
    if has_bar && stmts.iter().any(|t| t.first().is_some_and(|op| op.starts_with("brx."))) { return false; }
    !stmts.iter().enumerate().any(|(i, t)| bra_target(t).and_then(|dst| labels.get(dst).copied()).is_some_and(|hdr| hdr <= i && loop_has_early_exit(&stmts, &labels, hdr, i)))
}
#[rustfmt::skip]
fn check_launch(g: (u32, u32, u32), b: (u32, u32, u32)) -> bool {
    let t = b.0.checked_mul(b.1).and_then(|v| v.checked_mul(b.2));
    g.0 > 0 && g.1 > 0 && g.2 > 0 && t.is_some_and(|n| n > 0 && n <= MAX_THREADS_PER_BLOCK && n % 32 == 0)
}
#[rustfmt::skip]
fn format_kernels_json(kernels: &[PtxKernelAudit]) -> String {
    let mut s = String::from("[");
    for (i, k) in kernels.iter().enumerate() {
        let sep = if i > 0 { "," } else { "" };
        let _ = write!(s, "{sep}{{\"name\":\"{}\",\"contract_id\":\"{}\",\"equation\":\"{}\",\"target_present\":{},\"barrier_safe\":{},\"tile_valid\":{},\"launch_bounds_valid\":{},\"ptx_sha256\":\"{}\"}}", k.name, k.contract_id, k.equation, k.target_present, k.barrier_safe, k.tile_valid, k.launch_bounds_valid, k.ptx_sha256);
    }
    s.push(']'); s
}
/// Audits `inputs` and emits a deterministic SHA-256-sealed [`PtxIrAuditReceipt`].
#[rustfmt::skip]
pub fn audit_ptx_kernels(inputs: &[PtxAuditInput<'_>]) -> Result<PtxIrAuditReceipt, String> {
    if inputs.len() < MIN_KERNELS_REQUIRED { return Err(format!("anti-vacuity refusal: audited {} kernels, minimum required is {MIN_KERNELS_REQUIRED}", inputs.len())); }
    let (mut seen, mut kernels) = (HashSet::with_capacity(inputs.len()), Vec::with_capacity(inputs.len()));
    for inp in inputs {
        if !valid_id(inp.name) || !valid_id(inp.contract_id) || !valid_id(inp.equation) { return Err("invalid kernel audit metadata: empty or unescaped JSON character".into()); }
        if !seen.insert(inp.name) { return Err(format!("duplicate kernel name in audit: {}", inp.name)); }
        kernels.push(PtxKernelAudit {
            name: inp.name.into(), contract_id: inp.contract_id.into(), equation: inp.equation.into(),
            target_present: check_target(inp.ptx, inp.target_sm), barrier_safe: check_barrier(inp.ptx),
            tile_valid: inp.shared_mem_bytes <= MAX_SHARED_MEM_BYTES && inp.shared_mem_bytes % 4 == 0,
            launch_bounds_valid: check_launch(inp.grid, inp.block), ptx_sha256: sha256_hex(inp.ptx.as_bytes()),
        });
    }
    kernels.sort_by(|a, b| a.name.cmp(&b.name));
    let failed_count = kernels.iter().filter(|k| !(k.target_present && k.barrier_safe && k.tile_valid && k.launch_bounds_valid)).count();
    let receipt_sha256 = sha256_hex(format_kernels_json(&kernels).as_bytes());
    Ok(PtxIrAuditReceipt { schema_version: SCHEMA_VERSION, min_kernels_required: MIN_KERNELS_REQUIRED, audited_count: kernels.len(), failed_count, passed: failed_count == 0, kernels, receipt_sha256 })
}
impl PtxIrAuditReceipt {
    #[must_use] #[rustfmt::skip]
    pub fn to_json(&self) -> String {
        let kj = format_kernels_json(&self.kernels);
        format!("{{\"schema_version\":\"{}\",\"min_kernels_required\":{},\"audited_count\":{},\"failed_count\":{},\"passed\":{},\"kernels\":{},\"receipt_sha256\":\"{}\"}}", self.schema_version, self.min_kernels_required, self.audited_count, self.failed_count, self.passed, kj, self.receipt_sha256)
    }
}
#[cfg(test)]
#[path = "ptx_ir_audit_tests.rs"]
mod tests;
