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

fn ensure(ok: bool, msg: impl FnOnce() -> String) -> Result<(), Box<dyn std::error::Error>> {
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

fn verify_header(r: &PtxAuditReceipt) -> Result<(), Box<dyn std::error::Error>> {
    ensure(r.schema_version == SCHEMA_VERSION, || {
        format!(
            "schema_version '{}' != '{SCHEMA_VERSION}'",
            r.schema_version
        )
    })?;
    ensure(r.min_kernels_required >= MIN_KERNELS_FLOOR, || {
        format!(
            "min_kernels_required {} < floor {MIN_KERNELS_FLOOR}",
            r.min_kernels_required
        )
    })?;
    ensure(r.audited_count == r.kernels.len(), || {
        format!(
            "audited_count {} != kernels.len() {}",
            r.audited_count,
            r.kernels.len()
        )
    })?;
    ensure(r.audited_count >= r.min_kernels_required, || {
        format!(
            "audited_count {} < min_kernels_required {}",
            r.audited_count, r.min_kernels_required
        )
    })?;
    ensure(r.failed_count == 0, || {
        format!("failed_count {} != 0", r.failed_count)
    })?;
    ensure(r.passed, || "receipt.passed is false".into())
}

fn verify_order_and_seal(r: &PtxAuditReceipt) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(w) = r.kernels.windows(2).find(|w| w[0].name >= w[1].name) {
        return Err(gate_err(format!(
            "kernels not strictly sorted: '{}' >= '{}'",
            w[0].name, w[1].name
        )));
    }
    let expected = canonical_kernels_sha256(&r.kernels)?;
    ensure(
        is_hex64(&r.receipt_sha256) && r.receipt_sha256 == expected,
        || {
            format!(
                "receipt_sha256 '{}' != computed '{expected}'",
                r.receipt_sha256
            )
        },
    )
}

fn verify_kernel(
    k: &KernelAuditEntry,
    contracts: &HashMap<&str, &Contract>,
) -> Result<(), Box<dyn std::error::Error>> {
    ensure(!k.name.trim().is_empty(), || "kernel name is empty".into())?;
    ensure(is_hex64(&k.ptx_sha256), || {
        format!("kernel '{}' invalid ptx_sha256", k.name)
    })?;
    let ok = k.target_present && k.barrier_safe && k.tile_valid && k.launch_bounds_valid;
    ensure(ok, || format!("kernel '{}' failed PTX checks", k.name))?;
    let c = contracts.get(k.contract_id.as_str()).ok_or_else(|| {
        gate_err(format!(
            "kernel '{}' unknown contract_id '{}'",
            k.name, k.contract_id
        ))
    })?;
    let eq = c.equations.get(k.equation.as_str()).ok_or_else(|| {
        gate_err(format!(
            "kernel '{}' unknown equation '{}'",
            k.name, k.equation
        ))
    })?;
    let linked = eq
        .lean_theorem
        .as_deref()
        .map(str::trim)
        .is_some_and(|t| !t.is_empty());
    ensure(linked, || {
        format!(
            "kernel '{}' '{}::{}' has no lean_theorem",
            k.name, k.contract_id, k.equation
        )
    })
}

/// Verify a `ptx-ir-audit-v1` receipt file against `contracts_dir`, writing status to `out`.
pub fn run_with_writer(
    receipt_path: &Path,
    contracts_dir: &Path,
    out: &mut impl std::io::Write,
) -> Result<(), Box<dyn std::error::Error>> {
    let corpus = collect_corpus(contracts_dir)?;
    let raw = std::fs::read_to_string(receipt_path)
        .map_err(|e| format!("read receipt {}: {e}", receipt_path.display()))?;
    let r: PtxAuditReceipt = serde_json::from_str(&raw)
        .map_err(|e| gate_err(format!("invalid ptx-ir-audit-v1 JSON: {e}")))?;
    verify_header(&r)?;
    verify_order_and_seal(&r)?;
    let contracts: HashMap<&str, _> = corpus.iter().map(|(s, c)| (s.as_str(), c)).collect();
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
pub fn run(receipt_path: &Path, contracts_dir: &Path) -> Result<(), Box<dyn std::error::Error>> {
    run_with_writer(receipt_path, contracts_dir, &mut std::io::stdout())
}

#[cfg(test)]
#[path = "ptx_audit_tests.rs"]
mod tests;
