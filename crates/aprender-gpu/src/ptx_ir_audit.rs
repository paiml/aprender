//! Pure-Rust PTX-IR audit runner and SHA-256 receipt emitter (`PV-PTX-LEAN-SYNERGY-001` PR 3b).
//! Always compiled in default CI with zero CUDA/GPU requirement.

use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::fmt::Write as _;

/// Minimum number of audited kernels required for anti-vacuity (Top 6 decode kernels).
pub const MIN_KERNELS_REQUIRED: usize = 6;
/// Maximum static shared memory bytes per block (48 KiB portable baseline).
pub const MAX_SHARED_MEM_BYTES: usize = 49_152;
/// Maximum threads per block (portable CUDA limit).
pub const MAX_THREADS_PER_BLOCK: u32 = 1024;
/// Receipt schema identifier consumed by `pv ptx-audit`.
pub const SCHEMA_VERSION: &str = "ptx-ir-audit-v1";

#[derive(Debug, Clone, Copy)]
pub struct PtxAuditInput<'a> {
    pub name: &'a str,
    pub contract_id: &'a str,
    pub equation: &'a str,
    pub ptx: &'a str,
    pub grid: (u32, u32, u32),
    pub block: (u32, u32, u32),
    pub shared_mem_bytes: usize,
    pub target_sm: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PtxKernelAudit {
    pub name: String,
    pub contract_id: String,
    pub equation: String,
    pub target_present: bool,
    pub barrier_safe: bool,
    pub tile_valid: bool,
    pub launch_bounds_valid: bool,
    pub ptx_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PtxIrAuditReceipt {
    pub schema_version: &'static str,
    pub min_kernels_required: usize,
    pub audited_count: usize,
    pub failed_count: usize,
    pub passed: bool,
    pub kernels: Vec<PtxKernelAudit>,
    pub receipt_sha256: String,
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .fold(String::with_capacity(64), |mut s, b| {
            let _ = write!(s, "{b:02x}");
            s
        })
}

fn valid_id(s: &str) -> bool {
    !s.is_empty() && !s.chars().any(|c| c == '"' || c == '\\' || c.is_control())
}

fn check_target(ptx: &str, target_sm: u32) -> bool {
    let want = format!(".target sm_{target_sm}");
    let (mut ver, mut addr64, mut targets, mut matched) = (false, false, 0usize, false);
    for l in ptx.lines().map(str::trim) {
        ver |= l.starts_with(".version ");
        addr64 |= l == ".address_size 64";
        if l.starts_with(".target ") {
            targets += 1;
            matched |= l == want;
        }
    }
    ver && addr64 && targets == 1 && matched
}

fn is_barrier_inst(l: &str) -> bool {
    l.contains("bar.sync") || l.contains("bar.arrive")
}

fn is_early_exit(l: &str) -> bool {
    l.contains("bra exit") || l.contains("bra.uni exit") || l == "ret;" || l.ends_with(" ret;")
}

fn loop_label_state(l: &str) -> Option<bool> {
    let lbl = l.strip_suffix(':').filter(|_| !l.starts_with('.'))?;
    lbl.contains("loop")
        .then(|| !lbl.ends_with("_done") && !lbl.ends_with("_end"))
}

fn check_barrier(ptx: &str) -> bool {
    if !ptx.lines().any(is_barrier_inst) {
        return true;
    }
    let (mut in_loop, mut bar_seen) = (false, false);
    for l in ptx.lines().map(str::trim) {
        if let Some(entered) = loop_label_state(l) {
            (in_loop, bar_seen) = (entered, false);
        } else if is_barrier_inst(l) {
            bar_seen = true;
        } else if in_loop && !bar_seen && is_early_exit(l) {
            return false;
        }
    }
    true
}

fn check_launch(g: (u32, u32, u32), b: (u32, u32, u32)) -> bool {
    let t = b.0.checked_mul(b.1).and_then(|v| v.checked_mul(b.2));
    g.0 > 0
        && g.1 > 0
        && g.2 > 0
        && t.is_some_and(|n| n > 0 && n <= MAX_THREADS_PER_BLOCK && n % 32 == 0)
}

fn format_kernels_json(kernels: &[PtxKernelAudit]) -> String {
    let mut s = String::from("[");
    for (i, k) in kernels.iter().enumerate() {
        let sep = if i > 0 { "," } else { "" };
        let _ = write!(
            s,
            "{sep}{{\"name\":\"{}\",\"contract_id\":\"{}\",\"equation\":\"{}\",\"target_present\":{},\"barrier_safe\":{},\"tile_valid\":{},\"launch_bounds_valid\":{},\"ptx_sha256\":\"{}\"}}",
            k.name, k.contract_id, k.equation, k.target_present, k.barrier_safe, k.tile_valid, k.launch_bounds_valid, k.ptx_sha256
        );
    }
    s.push(']');
    s
}

fn audit_one(inp: &PtxAuditInput<'_>) -> PtxKernelAudit {
    PtxKernelAudit {
        name: inp.name.into(),
        contract_id: inp.contract_id.into(),
        equation: inp.equation.into(),
        target_present: check_target(inp.ptx, inp.target_sm),
        barrier_safe: check_barrier(inp.ptx),
        tile_valid: inp.shared_mem_bytes <= MAX_SHARED_MEM_BYTES && inp.shared_mem_bytes % 4 == 0,
        launch_bounds_valid: check_launch(inp.grid, inp.block),
        ptx_sha256: sha256_hex(inp.ptx.as_bytes()),
    }
}

/// Audits `inputs` and emits a deterministic SHA-256-sealed [`PtxIrAuditReceipt`].
pub fn audit_ptx_kernels(inputs: &[PtxAuditInput<'_>]) -> Result<PtxIrAuditReceipt, String> {
    if inputs.len() < MIN_KERNELS_REQUIRED {
        return Err(format!(
            "anti-vacuity refusal: audited {} kernels, minimum required is {MIN_KERNELS_REQUIRED}",
            inputs.len()
        ));
    }
    let mut seen = HashSet::with_capacity(inputs.len());
    let mut kernels = Vec::with_capacity(inputs.len());
    for inp in inputs {
        if !valid_id(inp.name) || !valid_id(inp.contract_id) || !valid_id(inp.equation) {
            return Err("invalid kernel audit metadata: empty or unescaped JSON character".into());
        }
        if !seen.insert(inp.name) {
            return Err(format!("duplicate kernel name in audit: {}", inp.name));
        }
        kernels.push(audit_one(inp));
    }
    kernels.sort_by(|a, b| a.name.cmp(&b.name));
    let failed_count = kernels
        .iter()
        .filter(|k| !(k.target_present && k.barrier_safe && k.tile_valid && k.launch_bounds_valid))
        .count();
    let receipt_sha256 = sha256_hex(format_kernels_json(&kernels).as_bytes());
    Ok(PtxIrAuditReceipt {
        schema_version: SCHEMA_VERSION,
        min_kernels_required: MIN_KERNELS_REQUIRED,
        audited_count: kernels.len(),
        failed_count,
        passed: failed_count == 0,
        kernels,
        receipt_sha256,
    })
}

impl PtxIrAuditReceipt {
    #[must_use]
    pub fn to_json(&self) -> String {
        let kj = format_kernels_json(&self.kernels);
        format!(
            "{{\"schema_version\":\"{}\",\"min_kernels_required\":{},\"audited_count\":{},\"failed_count\":{},\"passed\":{},\"kernels\":{},\"receipt_sha256\":\"{}\"}}",
            self.schema_version, self.min_kernels_required, self.audited_count, self.failed_count, self.passed, kj, self.receipt_sha256
        )
    }
}

#[cfg(test)]
#[path = "ptx_ir_audit_tests.rs"]
mod tests;
