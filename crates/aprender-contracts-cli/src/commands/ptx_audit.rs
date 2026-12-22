//! `pv ptx-audit <receipt.json> --contracts <dir>` (PV-PTX-LEAN-SYNERGY-001 PR 4a).
//! Verifies a `ptx-ir-audit-v1` receipt against YAML contracts (zero `aprender-gpu` dep).

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::Path;

use provable_contracts::schema::Contract;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::contract_walk::{collect_corpus, GateRejected};

pub const SCHEMA_VERSION: &str = "ptx-ir-audit-v1";
pub const MIN_KERNELS_FLOOR: usize = 6;
type AuditResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KernelAuditEntry {
    pub name: String,
    pub contract_id: String,
    pub equation: String,
    pub target_present: bool,
    pub barrier_safe: bool,
    pub tile_valid: bool,
    pub launch_bounds_valid: bool,
    pub ptx_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PtxAuditReceipt {
    pub schema_version: String,
    pub min_kernels_required: usize,
    pub audited_count: usize,
    pub failed_count: usize,
    pub passed: bool,
    pub kernels: Vec<KernelAuditEntry>,
    pub receipt_sha256: String,
}

fn is_hex64(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_digit() || matches!(b, b'a'..=b'f'))
}

fn gate_err(msg: String) -> Box<dyn std::error::Error> {
    Box::new(GateRejected(msg))
}

fn ensure(ok: bool, msg: impl FnOnce() -> String) -> AuditResult {
    if ok {
        Ok(())
    } else {
        Err(gate_err(msg()))
    }
}

/// Lowercase hex SHA-256 over the compact canonical `kernels` JSON array.
pub fn canonical_kernels_sha256(k: &[KernelAuditEntry]) -> Result<String, serde_json::Error> {
    let mut out = String::with_capacity(64);
    for b in Sha256::digest(serde_json::to_vec(k)?) {
        let _ = write!(&mut out, "{b:02x}");
    }
    Ok(out)
}

fn verify_header(r: &PtxAuditReceipt) -> AuditResult {
    let (v, min, n, len) = (
        &r.schema_version,
        r.min_kernels_required,
        r.audited_count,
        r.kernels.len(),
    );
    ensure(v == SCHEMA_VERSION, || {
        format!("schema_version '{v}' != '{SCHEMA_VERSION}'")
    })?;
    ensure(min >= MIN_KERNELS_FLOOR, || {
        format!("min_kernels_required {min} < floor {MIN_KERNELS_FLOOR}")
    })?;
    ensure(n == len, || {
        format!("audited_count {n} != kernels.len() {len}")
    })?;
    ensure(n >= min, || {
        format!("audited_count {n} < min_kernels_required {min}")
    })?;
    ensure(r.failed_count == 0, || {
        format!("failed_count {} != 0", r.failed_count)
    })?;
    ensure(r.passed, || "receipt.passed is false".into())
}

fn verify_order_and_seal(r: &PtxAuditReceipt) -> AuditResult {
    if let Some(w) = r.kernels.windows(2).find(|w| w[0].name >= w[1].name) {
        return Err(gate_err(format!(
            "kernels not strictly sorted: '{}' >= '{}'",
            w[0].name, w[1].name
        )));
    }
    let exp = canonical_kernels_sha256(&r.kernels)?;
    let got = &r.receipt_sha256;
    ensure(is_hex64(got) && got == &exp, || {
        format!("receipt_sha256 '{got}' != '{exp}'")
    })
}

fn verify_kernel(k: &KernelAuditEntry, contracts: &HashMap<&str, &Contract>) -> AuditResult {
    let (n, cid, eq_name) = (&k.name, &k.contract_id, &k.equation);
    ensure(!n.trim().is_empty(), || "kernel name is empty".into())?;
    ensure(is_hex64(&k.ptx_sha256), || {
        format!("kernel '{n}' invalid ptx_sha256")
    })?;
    let ok = k.target_present && k.barrier_safe && k.tile_valid && k.launch_bounds_valid;
    ensure(ok, || format!("kernel '{n}' failed PTX checks"))?;
    let c = contracts
        .get(cid.as_str())
        .ok_or_else(|| gate_err(format!("kernel '{n}' unknown contract_id '{cid}'")))?;
    let eq = c
        .equations
        .get(eq_name.as_str())
        .ok_or_else(|| gate_err(format!("kernel '{n}' unknown equation '{eq_name}'")))?;
    let linked = eq
        .lean_theorem
        .as_deref()
        .map(str::trim)
        .is_some_and(|t| !t.is_empty());
    ensure(linked, || {
        format!("kernel '{n}' '{cid}::{eq_name}' has no lean_theorem")
    })
}

fn index_contracts(corpus: &[(String, Contract)]) -> AuditResult<HashMap<&str, &Contract>> {
    let mut map = HashMap::with_capacity(corpus.len());
    for (stem, c) in corpus {
        ensure(map.insert(stem.as_str(), c).is_none(), || {
            format!("duplicate contract stem '{stem}'")
        })?;
    }
    Ok(map)
}

/// Verify a `ptx-ir-audit-v1` receipt file against `contracts_dir`, writing status to `out`.
pub fn run_with_writer(
    receipt: &Path,
    contracts_dir: &Path,
    out: &mut impl std::io::Write,
) -> AuditResult {
    let corpus = collect_corpus(contracts_dir)?;
    let raw = std::fs::read_to_string(receipt)
        .map_err(|e| format!("read receipt {}: {e}", receipt.display()))?;
    let r: PtxAuditReceipt = serde_json::from_str(&raw)
        .map_err(|e| gate_err(format!("invalid ptx-ir-audit-v1 JSON: {e}")))?;
    verify_header(&r)?;
    verify_order_and_seal(&r)?;
    let contracts = index_contracts(&corpus)?;
    for k in &r.kernels {
        verify_kernel(k, &contracts)?;
    }
    writeln!(
        out,
        "ptx-audit: ok kernels={} contracts={} sha256={}",
        r.audited_count,
        contracts.len(),
        r.receipt_sha256
    )?;
    Ok(())
}

/// Verify a `ptx-ir-audit-v1` receipt file against `contracts_dir`.
pub fn run(receipt_path: &Path, contracts_dir: &Path) -> AuditResult {
    run_with_writer(receipt_path, contracts_dir, &mut std::io::stdout())
}
/// Analyze a single regular Rust kernel `.rs` file for a live production `#[contract(...)]`.
pub fn run_ratchet_with_writer(f: &Path, w: &mut impl std::io::Write) -> AuditResult {
    let p = f.display();
    let io = |x: std::io::Error| gate_err(format!("read {p}: {x}"));
    let md = std::fs::symlink_metadata(f).map_err(io)?;
    if !md.file_type().is_file() {
        return Err(gate_err(format!("{p}: not a regular file")));
    }
    let src = std::fs::read_to_string(f).map_err(io)?;
    if !provable_contracts::ptx_ratchet::analyze_rust_source(&src).map_err(gate_err)? {
        return Err(gate_err(format!("{p}: missing #[contract]")));
    }
    writeln!(w, "ptx-ratchet: ok {p}").map_err(Into::into)
}

#[cfg(test)]
#[path = "ptx_audit_tests.rs"]
mod tests;
