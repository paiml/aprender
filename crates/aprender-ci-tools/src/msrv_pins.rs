//! Verify every tracked `Cargo.toml` pins the workspace MSRV (#8467 KZN-MSRV).

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;
use std::process::Command;

#[rustfmt::skip]
const EXEMPT: &[&str] = &[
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
    let solo = !is_root && val.get("workspace").is_some();
    match pkg.get("rust-version") {
        Some(toml::Value::Table(t))
            if !solo
                && t.get("workspace").and_then(toml::Value::as_bool) == Some(true)
                && t.len() == 1 =>
        {
            Ok(true)
        }
        Some(toml::Value::String(s)) if solo && s == ws_msrv => Ok(true),
        Some(v) => Err(format!(
            "bad rust-version {v} (solo={solo}, want {ws_msrv})"
        )),
        None => Err(format!(
            "missing rust-version (solo={solo}, want {ws_msrv})"
        )),
    }
}

pub fn check_workspace_root(root: &Path) -> Result<usize, String> {
    let rsrc = fs::read_to_string(root.join("Cargo.toml")).map_err(|e| e.to_string())?;
    let rval: toml::Value = toml::from_str(&rsrc).map_err(|e| e.to_string())?;
    let ws_msrv = rval
        .get("workspace")
        .and_then(|w| w.get("package"))
        .and_then(|p| p.get("rust-version"))
        .and_then(toml::Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "root Cargo.toml lacks [workspace.package].rust-version".to_string())?;
    let out = Command::new("git")
        .args(["-C", &root.to_string_lossy(), "ls-files", "*Cargo.toml"])
        .output()
        .map_err(|e| e.to_string())?;
    if !out.status.success() {
        return Err("git ls-files failed".into());
    }
    let tracked: BTreeSet<String> = String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|l| !l.is_empty())
        .map(str::to_string)
        .collect();
    let exempt: BTreeSet<&str> = EXEMPT.iter().copied().collect();
    let mut errs: Vec<String> = exempt
        .iter()
        .filter(|e| !tracked.contains(**e))
        .map(|e| format!("stale EXEMPT entry: {e}"))
        .collect();
    let mut checked = 0usize;
    for rel in tracked.iter().filter(|r| !exempt.contains(r.as_str())) {
        match fs::read_to_string(root.join(rel))
            .map_err(|e| e.to_string())
            .and_then(|s| check_manifest_toml(&s, ws_msrv, rel == "Cargo.toml"))
        {
            Ok(true) => checked += 1,
            Ok(false) => {}
            Err(e) => errs.push(format!("{rel}: {e}")),
        }
    }
    if !errs.is_empty() {
        return Err(errs.join("\n"));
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
    #[rustfmt::skip]
    fn msrv_pins_unit_cases() {
        assert_eq!(check_manifest_toml("[package]\nname=\"a\"\nrust-version.workspace=true\n", "1.91", false), Ok(true));
        assert_eq!(check_manifest_toml("[ package ]\nname=\"a\"\nrust-version={workspace=true}\n", "1.91", false), Ok(true));
        assert_eq!(check_manifest_toml("[package]\nname=\"a\"\nrust-version=\"1.91\"\n[workspace]\n", "1.91", false), Ok(true));
        assert_eq!(check_manifest_toml("[workspace]\nmembers=[]\n", "1.91", false), Ok(false));
        for bad in [
            "[package]\nname=\"a\"\nrust-version=\"1.91\"\n",
            "[package]\nname=\"a\"\nrust-version=\"0.63.0\"\n[workspace]\n",
            "[package]\nname=\"a\"\nrust-version.workspace=true\n[workspace]\n",
            "[package]\nname=\"a\"\n[workspace]\n",
            "[package]\nname=\"a\"\n",
            "[\"\\u0070ackage\"]\nname=\"a\"\nrust-version=\"1.10\"\n",
            "package.name=\"a\"\npackage.rust-version=\"1.10\"\n",
            "[package]\nname=\"a\"\nd=\"\"\"\nrust-version.workspace=true\n\"\"\"\nrust-version=\"1.10\"\n",
        ] {
            assert!(check_manifest_toml(bad, "1.91", false).is_err(), "expected refusal: {bad}");
        }
    }

    #[test]
    fn msrv_pins_real_workspace_all_tracked_pinned() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("root");
        let n =
            check_workspace_root(root).expect("all tracked non-exempt Cargo.toml must pin MSRV");
        assert!(n >= 100, "expected >= 100 manifests, got {n}");
    }
}
