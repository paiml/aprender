//! Verify every tracked `Cargo.toml` pins the workspace MSRV (#8467 KZN-MSRV).

use std::collections::BTreeSet;
use std::{fs, path::Path, process::Command};

/// Non-product manifests allowed to omit `rust-version` (any declared pin is still checked).
#[rustfmt::skip]
const ALLOW_MISSING: &[&str] = &[
    // fixtures & depyler/oracle harnesses (non-workspace)
    "crates/aprender-contracts/tests/fixtures/bundle_hygiene/clean/Cargo.toml",
    "crates/aprender-contracts/tests/fixtures/bundle_hygiene/leak-git-dep/Cargo.toml",
    "tests/fixtures/ont/code-bound/crates/kern/Cargo.toml", "tests/fixtures/ont/code-ghost/crates/kern/Cargo.toml",
    "crates/aprender-verify-ml/depyler_tests/Cargo.toml", "tests/oracle/Cargo.toml",
    "tests/oracle/jena/Cargo.toml", "tests/oracle/owl/Cargo.toml",
    // fuzz harnesses (cargo-fuzz nightly) & doc/wasm demos
    "crates/aprender-gpu/fuzz/Cargo.toml", "crates/aprender-profile/fuzz/Cargo.toml",
    "crates/aprender-train/fuzz/Cargo.toml", "crates/aprender-verify/fuzz/Cargo.toml",
    "crates/aprender-db/wasm-pkg/Cargo.toml", "crates/aprender-orchestrate/book/examples/quick-start/Cargo.toml",
    // archived evidence & CUDA/cutile experiments
    "evidence/iq-dequant-3947/harness-core/Cargo.toml", "evidence/iq-dequant-3947/harness-serve/Cargo.toml",
    "experiments/cuda-oxide/gated-rmsnorm/Cargo.toml", "experiments/cuda-oxide/gated-rmsnorm/emit-baseline/Cargo.toml",
    "experiments/cuda-oxide/incremental-attention/Cargo.toml", "experiments/cuda-oxide/q4k-matvec/Cargo.toml",
    "experiments/cuda-oxide/q4k-matvec-reference/Cargo.toml", "experiments/cuda-oxide/rmsnorm/Cargo.toml",
    "experiments/cuda-oxide/rope/Cargo.toml", "experiments/cuda-oxide/swiglu/Cargo.toml",
    "experiments/cuda-rust-probes/cudacore/Cargo.toml", "experiments/cuda-rust-probes/cutile/Cargo.toml",
    "experiments/cutile/rmsnorm/Cargo.toml",
];

pub fn check_manifest_toml(
    src: &str,
    ws_msrv: &str,
    is_root: bool,
    allow_missing: bool,
) -> Result<bool, String> {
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
        None if allow_missing => Ok(false),
        None => Err(format!(
            "missing rust-version (solo={solo}, want {ws_msrv})"
        )),
    }
}

fn rel_path(root: &Path, path: &Path) -> Result<String, String> {
    Ok(path
        .strip_prefix(root)
        .map_err(|e| e.to_string())?
        .to_string_lossy()
        .replace('\\', "/"))
}

fn visit_manifest_entry(
    root: &Path,
    entry: &fs::DirEntry,
    out: &mut BTreeSet<String>,
) -> Result<(), String> {
    let path = entry.path();
    let name = entry.file_name();
    let ft = entry.file_type().map_err(|e| e.to_string())?;
    if ft.is_symlink() {
        let rel = rel_path(root, &path)?;
        if name == "Cargo.toml" {
            out.insert(rel);
            return Ok(());
        }
        return Err(format!(
            "symlink not allowed in fallback manifest walk: {rel}"
        ));
    }
    if ft.is_dir() {
        if !matches!(
            name.to_str(),
            Some(".git" | "target" | "node_modules" | ".cargo")
        ) {
            walk_manifests(root, &path, out)?;
        }
        return Ok(());
    }
    if ft.is_file() && name == "Cargo.toml" {
        out.insert(rel_path(root, &path)?);
    }
    Ok(())
}

fn walk_manifests(root: &Path, dir: &Path, out: &mut BTreeSet<String>) -> Result<(), String> {
    for entry in fs::read_dir(dir).map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        visit_manifest_entry(root, &entry, out)?;
    }
    Ok(())
}

fn collect_manifests(root: &Path) -> Result<BTreeSet<String>, String> {
    let git_out = Command::new("git")
        .args([
            "-c",
            "safe.directory=*",
            "-C",
            &root.to_string_lossy(),
            "ls-files",
            "*Cargo.toml",
        ])
        .output();
    if let Some(out) = git_out.ok().filter(|o| o.status.success()) {
        let tracked: BTreeSet<String> = String::from_utf8_lossy(&out.stdout)
            .lines()
            .filter(|l| !l.is_empty())
            .map(str::to_string)
            .collect();
        if !tracked.is_empty() {
            return Ok(tracked);
        }
    }
    let mut found = BTreeSet::new();
    walk_manifests(root, root, &mut found)?;
    Ok(found)
}

pub fn check_workspace_root(root: &Path) -> Result<usize, String> {
    check_workspace_root_with_allow(root, ALLOW_MISSING)
}

fn check_workspace_root_with_allow(root: &Path, allow_missing: &[&str]) -> Result<usize, String> {
    let rval: toml::Value =
        toml::from_str(&fs::read_to_string(root.join("Cargo.toml")).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    let ws_msrv = rval
        .get("workspace")
        .and_then(|w| w.get("package"))
        .and_then(|p| p.get("rust-version"))
        .and_then(toml::Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "root Cargo.toml lacks [workspace.package].rust-version".to_string())?;
    let tracked = collect_manifests(root)?;
    let exempt: BTreeSet<&str> = allow_missing.iter().copied().collect();
    let mut errs: Vec<String> = exempt
        .iter()
        .filter(|e| !tracked.contains(**e))
        .map(|e| format!("stale ALLOW_MISSING: {e}"))
        .collect();
    let mut checked = 0usize;
    for rel in &tracked {
        let res = fs::read_to_string(root.join(rel))
            .map_err(|e| e.to_string())
            .and_then(|s| {
                check_manifest_toml(
                    &s,
                    ws_msrv,
                    rel == "Cargo.toml",
                    exempt.contains(rel.as_str()),
                )
            });
        match res {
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
        assert_eq!(check_manifest_toml("[package]\nname=\"a\"\nrust-version.workspace=true\n", "1.91", false, false), Ok(true));
        assert_eq!(check_manifest_toml("[ package ]\nname=\"a\"\nrust-version={workspace=true}\n", "1.91", false, false), Ok(true));
        assert_eq!(check_manifest_toml("[package]\nname=\"a\"\nrust-version=\"1.91\"\n[workspace]\n", "1.91", false, false), Ok(true));
        assert_eq!(check_manifest_toml("[package]\nname=\"a\"\n[workspace]\n", "1.91", false, true), Ok(false));
        assert!(check_manifest_toml("[package]\nname=\"a\"\nrust-version=\"0.63.0\"\n[workspace]\n", "1.91", false, true).is_err());
        for bad in [
            "[package]\nname=\"a\"\nrust-version=\"1.91\"\n", "[package]\nname=\"a\"\nrust-version=\"0.63.0\"\n[workspace]\n",
            "[package]\nname=\"a\"\nrust-version.workspace=true\n[workspace]\n", "[package]\nname=\"a\"\n[workspace]\n",
            "[package]\nname=\"a\"\n", "[\"\\u0070ackage\"]\nname=\"a\"\nrust-version=\"1.10\"\n",
            "package.name=\"a\"\npackage.rust-version=\"1.10\"\n",
            "[package]\nname=\"a\"\nd=\"\"\"\nrust-version.workspace=true\n\"\"\"\nrust-version=\"1.10\"\n",
        ] { assert!(check_manifest_toml(bad, "1.91", false, false).is_err(), "expected refusal: {bad}"); }
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().and_then(Path::parent).expect("root");
        let n = check_workspace_root(root).expect("all tracked Cargo.toml must pin or validly omit MSRV");
        assert!(n >= 101, "expected >= 101 pinned manifests, got {n}");
    }

    #[test]
    fn msrv_pins_non_git_fallback() {
        let tmp = std::env::temp_dir().join(format!("msrv-pins-cleanroom-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(tmp.join("crates/good")).expect("mkdir good");
        fs::create_dir_all(tmp.join("target/ignored")).expect("mkdir target");
        fs::write(
            tmp.join("Cargo.toml"),
            "[workspace.package]\nrust-version = \"1.91\"\n[package]\nname = \"r\"\nrust-version.workspace = true\n",
        )
        .expect("write root");
        fs::write(
            tmp.join("crates/good/Cargo.toml"),
            "[package]\nname = \"g\"\nrust-version.workspace = true\n",
        )
        .expect("write good");
        fs::write(
            tmp.join("target/ignored/Cargo.toml"),
            "[package]\nname = \"ignored\"\n",
        )
        .expect("write target");

        assert_eq!(check_workspace_root_with_allow(&tmp, &[]), Ok(2));

        fs::create_dir_all(tmp.join("crates/bad")).expect("mkdir bad");
        fs::write(
            tmp.join("crates/bad/Cargo.toml"),
            "[package]\nname = \"b\"\n",
        )
        .expect("write bad");
        let err = check_workspace_root_with_allow(&tmp, &[]).expect_err("bad member must fail");
        assert!(
            err.contains("crates/bad/Cargo.toml") && err.contains("missing rust-version"),
            "unexpected error: {err}"
        );
        let _ = fs::remove_dir_all(tmp.join("crates/bad"));

        #[cfg(unix)]
        {
            let target = std::env::temp_dir()
                .join(format!("msrv-pins-sym-target-{}.toml", std::process::id()));
            fs::write(&target, "[package]\nname = \"sym\"\n").expect("write symlink target");
            fs::create_dir_all(tmp.join("crates/sym")).expect("mkdir sym");
            std::os::unix::fs::symlink(&target, tmp.join("crates/sym/Cargo.toml"))
                .expect("symlink Cargo.toml");
            let sym_err = check_workspace_root_with_allow(&tmp, &[])
                .expect_err("symlinked bad manifest must fail");
            assert!(
                sym_err.contains("crates/sym/Cargo.toml")
                    && sym_err.contains("missing rust-version"),
                "unexpected symlink error: {sym_err}"
            );
            let _ = fs::remove_file(&target);
        }

        let _ = fs::remove_dir_all(&tmp);
    }
}
