//! Verify every tracked `Cargo.toml` pins the workspace MSRV (#8467 KZN-MSRV):
//! workspace members inherit via `rust-version.workspace = true`; standalone
//! `[workspace]` crates pin `rust-version = "<ws_msrv>"`; non-product fixtures,
//! fuzz harnesses, experiments, and oracle crates are explicitly named below.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;
use std::process::Command;

#[rustfmt::skip]
const EXEMPT_MANIFESTS: &[&str] = &[
    "book/crates/aprender-shell/Cargo.toml", "crates/aprender-db/wasm-pkg/Cargo.toml",
    "crates/aprender-contracts/tests/fixtures/bundle_hygiene/clean/Cargo.toml",
    "crates/aprender-contracts/tests/fixtures/bundle_hygiene/leak-git-dep/Cargo.toml",
    "crates/aprender-gpu/fuzz/Cargo.toml", "crates/aprender-profile/fuzz/Cargo.toml",
    "crates/aprender-train/fuzz/Cargo.toml", "crates/aprender-verify/fuzz/Cargo.toml",
    "crates/aprender-orchestrate/book/examples/quick-start/Cargo.toml",
    "crates/aprender-verify-ml/depyler_tests/Cargo.toml",
    "evidence/iq-dequant-3947/harness-core/Cargo.toml", "evidence/iq-dequant-3947/harness-serve/Cargo.toml",
    "experiments/cuda-oxide/gated-rmsnorm/Cargo.toml", "experiments/cuda-oxide/gated-rmsnorm/emit-baseline/Cargo.toml",
    "experiments/cuda-oxide/incremental-attention/Cargo.toml", "experiments/cuda-oxide/q4k-matvec/Cargo.toml",
    "experiments/cuda-oxide/q4k-matvec-reference/Cargo.toml", "experiments/cuda-oxide/rmsnorm/Cargo.toml",
    "experiments/cuda-oxide/rope/Cargo.toml", "experiments/cuda-oxide/swiglu/Cargo.toml",
    "experiments/cuda-rust-probes/cudacore/Cargo.toml", "experiments/cuda-rust-probes/cutile/Cargo.toml",
    "experiments/cutile/rmsnorm/Cargo.toml",
    "tests/fixtures/ont/code-bound/crates/kern/Cargo.toml", "tests/fixtures/ont/code-ghost/crates/kern/Cargo.toml",
    "tests/oracle/Cargo.toml", "tests/oracle/jena/Cargo.toml", "tests/oracle/owl/Cargo.toml",
];

pub fn check_manifest_toml(src: &str, ws_msrv: &str, is_root: bool) -> Result<bool, String> {
    let val: toml::Value = toml::from_str(src).map_err(|e| format!("invalid TOML: {e}"))?;
    let Some(pkg) = val.get("package").and_then(toml::Value::as_table) else {
        return Ok(false);
    };
    let standalone = !is_root && val.get("workspace").is_some();
    match pkg.get("rust-version") {
        Some(toml::Value::Table(t))
            if !standalone
                && t.get("workspace").and_then(toml::Value::as_bool) == Some(true)
                && t.len() == 1 =>
        {
            Ok(true)
        }
        Some(toml::Value::String(s)) if standalone && s == ws_msrv => Ok(true),
        Some(other) if standalone => Err(format!(
            "standalone [package].rust-version must equal \"{ws_msrv}\", got {other}"
        )),
        Some(other) => Err(format!(
            "[package].rust-version must be `rust-version.workspace = true`, got {other}"
        )),
        None => Err(format!(
            "[package] lacks {}",
            if standalone {
                format!("rust-version = \"{ws_msrv}\"")
            } else {
                "rust-version.workspace = true".into()
            }
        )),
    }
}

pub fn check_workspace_root(root: &Path) -> Result<usize, String> {
    let root_src =
        fs::read_to_string(root.join("Cargo.toml")).map_err(|e| format!("read root: {e}"))?;
    let root_val: toml::Value =
        toml::from_str(&root_src).map_err(|e| format!("parse root: {e}"))?;
    let ws_msrv = root_val
        .get("workspace")
        .and_then(|w| w.get("package"))
        .and_then(|p| p.get("rust-version"))
        .and_then(toml::Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "root Cargo.toml lacks [workspace.package].rust-version".to_string())?;
    let out = Command::new("git")
        .args(["-C", &root.to_string_lossy(), "ls-files", "*Cargo.toml"])
        .output()
        .map_err(|e| format!("git ls-files: {e}"))?;
    if !out.status.success() {
        return Err("git ls-files *Cargo.toml failed".into());
    }
    let tracked: BTreeSet<String> = String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|l| !l.is_empty())
        .map(str::to_string)
        .collect();
    let exempt: BTreeSet<&str> = EXEMPT_MANIFESTS.iter().copied().collect();
    let mut errors: Vec<String> = exempt
        .iter()
        .filter(|e| !tracked.contains(**e))
        .map(|e| format!("stale EXEMPT_MANIFESTS entry: {e}"))
        .collect();
    let mut checked = 0usize;
    for rel in &tracked {
        if exempt.contains(rel.as_str()) {
            continue;
        }
        let src = match fs::read_to_string(root.join(rel)) {
            Ok(s) => s,
            Err(e) => {
                errors.push(format!("read {rel}: {e}"));
                continue;
            }
        };
        match check_manifest_toml(&src, ws_msrv, rel == "Cargo.toml") {
            Ok(true) => checked += 1,
            Ok(false) => {}
            Err(e) => errors.push(format!("{rel}: {e}")),
        }
    }
    if !errors.is_empty() {
        return Err(errors.join("\n"));
    }
    if checked == 0 {
        return Err("anti-vacuity: 0 package manifests checked".into());
    }
    Ok(checked)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn msrv_pins_accepts_workspace_and_standalone_forms() {
        assert_eq!(
            check_manifest_toml(
                "[package]\nname = \"a\"\nrust-version.workspace = true\n",
                "1.91",
                false
            ),
            Ok(true)
        );
        assert_eq!(
            check_manifest_toml(
                "[ package ]\nname = \"a\"\nrust-version = { workspace = true }\n",
                "1.91",
                false
            ),
            Ok(true)
        );
        assert_eq!(
            check_manifest_toml(
                "[package]\nname = \"a\"\nrust-version = \"1.91\"\n[workspace]\n",
                "1.91",
                false
            ),
            Ok(true)
        );
        assert_eq!(
            check_manifest_toml("[workspace]\nmembers = []\n", "1.91", false),
            Ok(false)
        );
    }

    #[test]
    fn msrv_pins_refuses_literals_missing_and_tricks() {
        for bad in [
            "[package]\nname = \"a\"\nrust-version = \"1.91\"\n",
            "[package]\nname = \"a\"\nrust-version = \"0.63.0\"\n[workspace]\n",
            "[package]\nname = \"a\"\nrust-version.workspace = true\n[workspace]\n",
            "[package]\nname = \"a\"\n[workspace]\n",
            "[package]\nname = \"a\"\n",
            "[\"\\u0070ackage\"]\nname = \"a\"\nrust-version = \"1.10\"\n",
            "package.name = \"a\"\npackage.rust-version = \"1.10\"\n",
            "[package]\nname = \"a\"\ndesc = \"\"\"\nrust-version.workspace = true\n\"\"\"\nrust-version = \"1.10\"\n",
        ] {
            assert!(check_manifest_toml(bad, "1.91", false).is_err(), "expected refusal for:\n{bad}");
        }
    }

    #[test]
    fn msrv_pins_real_workspace_all_tracked_pinned() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("workspace root");
        let n = check_workspace_root(root)
            .expect("all tracked non-exempt Cargo.toml must pin workspace MSRV");
        assert!(
            n >= 100,
            "expected >= 100 tracked package manifests, got {n}"
        );
    }
}
