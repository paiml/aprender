//! Build script for simular: `APR_GIT_SHA` and the contract assertions for `#[contract]`.
//!
//! It prints no wall-clock value: one would change the crate on every run and every
//! compiler cache would miss it and all that depends on it.
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::Path;

fn main() {
    // #4219: stamp APR_GIT_SHA for `--version` before anything can return early.
    build_sha::emit();

    // Emit contract assertions from YAML
    emit_contract_assertions();
}

#[derive(Deserialize, Default)]
struct ContractYaml {
    #[serde(default)]
    equations: BTreeMap<String, EquationYaml>,
}

#[derive(Deserialize, Default)]
struct EquationYaml {
    #[serde(default)]
    preconditions: Vec<String>,
    #[serde(default)]
    postconditions: Vec<String>,
    #[allow(dead_code)]
    #[serde(default)]
    lean_theorem: Option<String>,
}

#[derive(Deserialize)]
struct BindingFile {
    #[allow(dead_code)]
    version: String,
    bindings: Vec<Binding>,
}

#[derive(Deserialize)]
struct Binding {
    contract: String,
    equation: String,
    status: String,
}

fn emit_contract_assertions() {
    emit_local_assertions();
    enforce_provable_binding();
}

fn emit_local_assertions() {
    let contracts_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("contracts");
    if !contracts_dir.exists() {
        return;
    }
    let Ok(entries) = std::fs::read_dir(&contracts_dir) else {
        return;
    };
    let mut total_pre = 0usize;
    let mut total_post = 0usize;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("yaml") {
            continue;
        }
        emit_contract_file(&path, &mut total_pre, &mut total_post);
    }
    println!(
        "cargo:warning=[contract] Assertions: {total_pre} preconditions, {total_post} postconditions from YAML"
    );
}

fn emit_contract_file(path: &Path, total_pre: &mut usize, total_post: &mut usize) {
    println!("cargo:rerun-if-changed={}", path.display());
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown");
    let Ok(content) = std::fs::read_to_string(path) else {
        return;
    };
    let Ok(contract) = serde_saphyr::from_str::<ContractYaml>(&content) else {
        return;
    };
    for (eq_name, equation) in &contract.equations {
        let key = build_sha::env_key(stem, eq_name);
        emit_pre_post(&key, equation, total_pre, total_post);
    }
}

fn emit_pre_post(
    key: &str,
    equation: &EquationYaml,
    total_pre: &mut usize,
    total_post: &mut usize,
) {
    let pre_count = equation.preconditions.len();
    if pre_count > 0 {
        println!("cargo:rustc-env={key}_PRE_COUNT={pre_count}");
        for (i, pre) in equation.preconditions.iter().enumerate() {
            println!("cargo:rustc-env={key}_PRE_{i}={pre}");
        }
        *total_pre += pre_count;
    }
    let post_count = equation.postconditions.len();
    if post_count > 0 {
        println!("cargo:rustc-env={key}_POST_COUNT={post_count}");
        for (i, post) in equation.postconditions.iter().enumerate() {
            println!("cargo:rustc-env={key}_POST_{i}={post}");
        }
        *total_post += post_count;
    }
}

fn enforce_provable_binding() {
    let binding_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../contracts/simular/binding.yaml");

    println!("cargo:rerun-if-changed={}", binding_path.display());

    if !binding_path.exists() {
        return;
    }
    let Ok(yaml) = std::fs::read_to_string(&binding_path) else {
        return;
    };
    let Ok(bf) = serde_saphyr::from_str::<BindingFile>(&yaml) else {
        return;
    };

    let gaps = emit_binding_vars(&bf);
    let total = u32::try_from(bf.bindings.len()).unwrap_or(u32::MAX);
    let implemented = total - u32::try_from(gaps.len()).unwrap_or(u32::MAX);
    println!(
        "cargo:warning=[contract] AllImplemented: {implemented}/{total} implemented, {} gaps",
        gaps.len()
    );
    for g in &gaps {
        println!("cargo:warning=[contract] UNALLOWED GAP: {g}");
    }
    assert!(
        gaps.is_empty(),
        "[contract] AllImplemented: {} gap(s). Fix bindings or update status.",
        gaps.len()
    );
}

fn emit_binding_vars(bf: &BindingFile) -> Vec<String> {
    let mut gaps = Vec::new();
    for b in &bf.bindings {
        let var = build_sha::env_key(b.contract.trim_end_matches(".yaml"), &b.equation);
        println!("cargo:rustc-env={var}={}", b.status);
        if b.status != "implemented" {
            gaps.push(var);
        }
    }
    gaps
}
