//! Verify every workspace package manifest (`Cargo.toml` + `crates/*/Cargo.toml`,
//! including excluded crates) inherits `[workspace.package].rust-version` via
//! `rust-version.workspace = true` using the real `toml` parser (#8467 KZN-MSRV).

use std::fs;
use std::path::Path;

/// Check a single manifest's TOML text.
/// Returns `Ok(true)` if `[package]` pins `rust-version.workspace = true`,
/// `Ok(false)` if the manifest has no `[package]` table (virtual workspace),
/// or `Err(reason)` if `[package]` is missing the pin or uses a literal version.
pub fn check_manifest_toml(src: &str) -> Result<bool, String> {
    let val: toml::Value = toml::from_str(src).map_err(|e| format!("invalid TOML: {e}"))?;
    let Some(pkg) = val.get("package").and_then(toml::Value::as_table) else {
        return Ok(false);
    };
    match pkg.get("rust-version") {
        Some(toml::Value::Table(t))
            if t.get("workspace").and_then(toml::Value::as_bool) == Some(true) && t.len() == 1 =>
        {
            Ok(true)
        }
        Some(other) => Err(format!(
            "[package].rust-version must be `rust-version.workspace = true`, got {other}"
        )),
        None => Err("[package] lacks `rust-version.workspace = true`".to_string()),
    }
}

/// Check root `[workspace.package].rust-version` and every package manifest under `root`.
pub fn check_workspace_root(root: &Path) -> Result<usize, String> {
    let root_toml = root.join("Cargo.toml");
    let root_src =
        fs::read_to_string(&root_toml).map_err(|e| format!("read {}: {e}", root_toml.display()))?;
    let root_val: toml::Value =
        toml::from_str(&root_src).map_err(|e| format!("parse {}: {e}", root_toml.display()))?;
    let ws_msrv = root_val
        .get("workspace")
        .and_then(|w| w.get("package"))
        .and_then(|p| p.get("rust-version"))
        .and_then(toml::Value::as_str)
        .filter(|s| !s.is_empty());
    if ws_msrv.is_none() {
        return Err(format!(
            "{} lacks [workspace.package] rust-version = \"X.Y\"",
            root_toml.display()
        ));
    }

    let mut checked = 0usize;
    let mut errors = Vec::new();
    match check_manifest_toml(&root_src) {
        Ok(true) => checked += 1,
        Ok(false) => {}
        Err(e) => errors.push(format!("{}: {e}", root_toml.display())),
    }
    let crates_dir = root.join("crates");
    if let Ok(entries) = fs::read_dir(&crates_dir) {
        let mut paths: Vec<_> = entries
            .filter_map(Result::ok)
            .map(|e| e.path().join("Cargo.toml"))
            .filter(|p| p.is_file())
            .collect();
        paths.sort();
        for p in paths {
            let src = match fs::read_to_string(&p) {
                Ok(s) => s,
                Err(e) => {
                    errors.push(format!("read {}: {e}", p.display()));
                    continue;
                }
            };
            match check_manifest_toml(&src) {
                Ok(true) => checked += 1,
                Ok(false) => {}
                Err(e) => errors.push(format!("{}: {e}", p.display())),
            }
        }
    }
    if !errors.is_empty() {
        return Err(errors.join("\n"));
    }
    if checked == 0 {
        return Err(format!(
            "anti-vacuity: 0 package manifests under {}",
            root.display()
        ));
    }
    Ok(checked)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn msrv_pins_accepts_workspace_inheritance_forms() {
        assert_eq!(
            check_manifest_toml("[package]\nname = \"a\"\nrust-version.workspace = true\n"),
            Ok(true)
        );
        assert_eq!(
            check_manifest_toml("[ package ]\nname = \"a\"\nrust-version = { workspace = true }\n"),
            Ok(true)
        );
        assert_eq!(
            check_manifest_toml("[workspace]\nmembers = []\n"),
            Ok(false)
        );
    }

    #[test]
    fn msrv_pins_refuses_literals_missing_and_tricks() {
        for bad in [
            "[package]\nname = \"a\"\nrust-version = \"1.91\"\n",
            "[package]\nname = \"a\"\nrust-version = \"1.10\"\n",
            "[package]\nname = \"a\"\n",
            "[\"\\u0070ackage\"]\nname = \"a\"\nrust-version = \"1.10\"\n",
            "package.name = \"a\"\npackage.rust-version = \"1.10\"\n",
            "[package]\nname = \"a\"\ndesc = \"\"\"\nrust-version.workspace = true\n\"\"\"\nrust-version = \"1.10\"\n",
        ] {
            assert!(check_manifest_toml(bad).is_err(), "expected refusal for:\n{bad}");
        }
    }

    #[test]
    fn msrv_pins_real_workspace_all_pinned() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("workspace root");
        let n = check_workspace_root(root)
            .expect("all workspace package manifests must pin rust-version.workspace = true");
        assert!(n >= 90, "expected >= 90 package manifests, got {n}");
    }
}
