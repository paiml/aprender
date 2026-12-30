//! Build script helper for consuming crates.
//!
//! Consuming crates (realizar, aprender, trueno, entrenar) use this module
//! in their `build.rs` to:
//!
//! 1. Read `binding.yaml` and extract all implemented bindings
//! 2. Set `CONTRACT_<NAME>_<EQ>=bound` env vars for each binding
//! 3. Fail the build if any binding has status `not_implemented`
//!
//! ## Usage in build.rs
//!
//! ```rust,ignore
//! // build.rs
//! fn main() {
//!     provable_contracts::build_helper::verify_bindings(
//!         "../provable-contracts/contracts/aprender/binding.yaml",
//!         BindingPolicy::AllImplemented,
//!     );
//! }
//! ```

use std::path::Path;

use crate::binding::{BindingRegistry, ImplStatus};

/// Policy for handling unimplemented bindings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BindingPolicy {
    /// All bindings must have status `implemented`. Any `partial` or
    /// `not_implemented` binding is a compile error.
    AllImplemented,

    /// Only `implemented` bindings get env vars. `partial` and
    /// `not_implemented` are warnings (printed to cargo stderr).
    WarnOnGaps,

    /// Tiered: `not_implemented` is an error, `partial` is a warning.
    TieredEnforcement,
}

/// Result of binding verification.
#[derive(Debug)]
pub struct VerifyResult {
    /// Number of bindings that got env vars set.
    pub bound_count: usize,
    /// Number of partial bindings (warnings).
    pub partial_count: usize,
    /// Number of not-implemented bindings (errors or warnings depending on policy).
    pub not_implemented_count: usize,
}

/// Read `binding.yaml` and set `CONTRACT_*` env vars for `#[contract]` macros.
///
/// Call this from your `build.rs`. It:
/// 1. Parses the binding YAML
/// 2. For each `implemented` binding, emits `cargo:rustc-env=CONTRACT_<KEY>=bound`
/// 3. Enforces the given policy for gaps
///
/// # Panics
///
/// Panics (failing the build) if:
/// - The binding YAML cannot be read or parsed
/// - Policy is `AllImplemented` and any binding is not `implemented`
/// - Policy is `TieredEnforcement` and any binding is `not_implemented`
#[allow(clippy::too_many_lines)]
pub fn verify_bindings(binding_yaml_path: &str, policy: BindingPolicy) -> VerifyResult {
    let path = Path::new(binding_yaml_path);

    // Rerun build.rs if binding.yaml changes
    println!("cargo:rerun-if-changed={binding_yaml_path}");

    // Also rerun if the contracts directory changes
    if let Some(parent) = path.parent() {
        if let Some(grandparent) = parent.parent() {
            println!("cargo:rerun-if-changed={}", grandparent.display());
        }
    }

    let yaml_content = std::fs::read_to_string(path).unwrap_or_else(|e| {
        panic!(
            "CONTRACT BUILD ERROR: Cannot read binding YAML at '{}': {e}\n\
             Hint: Ensure provable-contracts is checked out as a sibling directory.",
            path.display()
        );
    });

    let registry: BindingRegistry = serde_yaml::from_str(&yaml_content).unwrap_or_else(|e| {
        panic!(
            "CONTRACT BUILD ERROR: Cannot parse binding YAML at '{}': {e}",
            path.display()
        );
    });

    let mut result = VerifyResult {
        bound_count: 0,
        partial_count: 0,
        not_implemented_count: 0,
    };

    for binding in &registry.bindings {
        let env_key = env_key(&binding.contract, &binding.equation);

        match binding.status {
            ImplStatus::Implemented => {
                println!("cargo:rustc-env={env_key}=bound");
                result.bound_count += 1;
            }
            ImplStatus::Partial => {
                result.partial_count += 1;
                match policy {
                    BindingPolicy::AllImplemented => {
                        panic!(
                            "CONTRACT BUILD ERROR: Binding {}.{} has status 'partial'. \
                             Policy requires all bindings to be 'implemented'.\n\
                             Module: {}\n\
                             See: unified-contract-by-design.md §10",
                            binding.contract,
                            binding.equation,
                            binding.module_path.as_deref().unwrap_or("(unknown)"),
                        );
                    }
                    BindingPolicy::WarnOnGaps | BindingPolicy::TieredEnforcement => {
                        println!(
                            "cargo:warning=CONTRACT: partial binding {}.{} ({})",
                            binding.contract,
                            binding.equation,
                            binding.module_path.as_deref().unwrap_or("?"),
                        );
                        // Still set env var for partial — the function exists, just incomplete
                        println!("cargo:rustc-env={env_key}=partial");
                    }
                }
            }
            ImplStatus::NotImplemented => {
                result.not_implemented_count += 1;
                match policy {
                    BindingPolicy::AllImplemented | BindingPolicy::TieredEnforcement => {
                        panic!(
                            "CONTRACT BUILD ERROR: Binding {}.{} has status 'not_implemented'. \
                             All bindings must be implemented.\n\
                             Equation: {}\n\
                             Target: {}\n\
                             See: unified-contract-by-design.md §10",
                            binding.contract,
                            binding.equation,
                            binding.equation,
                            binding.module_path.as_deref().unwrap_or("(unassigned)"),
                        );
                    }
                    BindingPolicy::WarnOnGaps => {
                        println!(
                            "cargo:warning=CONTRACT: not_implemented binding {}.{} ({})",
                            binding.contract,
                            binding.equation,
                            binding.module_path.as_deref().unwrap_or("?"),
                        );
                    }
                }
            }
            ImplStatus::Pending => {
                result.not_implemented_count += 1;
                println!(
                    "cargo:warning=CONTRACT: pending binding {}.{} ({})",
                    binding.contract,
                    binding.equation,
                    binding.module_path.as_deref().unwrap_or("?"),
                );
            }
        }
    }

    println!(
        "cargo:warning=CONTRACT: {}/{} bindings bound ({} partial, {} not_implemented)",
        result.bound_count,
        registry.bindings.len(),
        result.partial_count,
        result.not_implemented_count,
    );

    result
}

/// Verify that functions named in binding.yaml actually exist in the crate source.
///
/// Scans `src_dir` for `pub fn <name>` declarations and checks that every
/// `function` field in the binding registry has a matching source function.
/// Returns the names of missing functions. If the list is non-empty and
/// `hard_fail` is true, panics to fail the build.
///
/// This closes the "ghost binding" gap where `status: implemented` passes
/// build.rs but the actual function doesn't exist (renamed, deleted, typo).
///
/// # Example
///
/// ```rust,ignore
/// // build.rs
/// let missing = provable_contracts::build_helper::verify_source_functions(
///     "../provable-contracts/contracts/aprender/binding.yaml",
///     "src/",
///     true, // hard fail
/// );
/// ```
pub fn verify_source_functions(
    binding_yaml_path: &str,
    src_dir: &str,
    hard_fail: bool,
) -> Vec<String> {
    let path = Path::new(binding_yaml_path);
    let registry: BindingRegistry = match std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read {binding_yaml_path}: {e}"))
        .and_then(|c| {
            serde_yaml::from_str(&c).map_err(|e| format!("cannot parse {binding_yaml_path}: {e}"))
        }) {
        Ok(registry) => registry,
        Err(why) => {
            // hard_fail must not turn a broken binding file into a green build (KZN-RESULT).
            if hard_fail {
                panic!("[contract] verify_source_functions: {why}");
            }
            println!("cargo:warning=verify_source_functions: {why}");
            return vec![];
        }
    };

    // Collect all function names from bindings
    let mut expected_fns: std::collections::HashSet<String> = std::collections::HashSet::new();
    for b in &registry.bindings {
        if b.status != ImplStatus::Implemented {
            continue;
        }
        if let Some(ref func) = b.function {
            // Extract just the function name (after last ::)
            let short = func.rsplit("::").next().unwrap_or(func);
            expected_fns.insert(short.to_lowercase());
        }
    }

    if expected_fns.is_empty() {
        return vec![];
    }

    // Scan source files for pub fn declarations
    let mut found_fns: std::collections::HashSet<String> = std::collections::HashSet::new();
    let src = Path::new(src_dir);
    if src.exists() {
        scan_source_fns(src, &mut found_fns);
    }
    // Also check crates/ subdirectory
    let crates_dir = Path::new("crates");
    if crates_dir.exists() {
        scan_source_fns(crates_dir, &mut found_fns);
    }

    let mut missing: Vec<String> = expected_fns
        .iter()
        .filter(|name| !found_fns.contains(name.as_str()))
        .cloned()
        .collect();
    missing.sort();

    if !missing.is_empty() {
        let count = missing.len();
        let sample: Vec<_> = missing.iter().take(10).collect();
        let msg = format!(
            "[contract] verify_source_functions: {count} bound function(s) not found in source: {}{}",
            sample
                .iter()
                .map(|s| s.as_str())
                .collect::<Vec<_>>()
                .join(", "),
            if count > 10 {
                format!(" (and {} more)", count - 10)
            } else {
                String::new()
            },
        );

        if hard_fail {
            panic!("{msg}");
        } else {
            println!("cargo:warning={msg}");
        }
    }

    missing
}

/// Recursively scan a directory for `pub fn` declarations.
fn scan_source_fns(dir: &Path, found: &mut std::collections::HashSet<String>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            if !is_scan_skipped_dir(&path) {
                scan_source_fns(&path, found);
            }
        } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            if let Ok(content) = std::fs::read_to_string(&path) {
                record_pub_fns(&content, found);
            }
        }
    }
}

/// `target` and `.git` are never scanned (behaviour-preserving split, KZN-RESULT).
fn is_scan_skipped_dir(path: &Path) -> bool {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    name == "target" || name == ".git"
}

/// Insert the lowercased name of every `pub fn` declared in `content`.
fn record_pub_fns(content: &str, found: &mut std::collections::HashSet<String>) {
    for line in content.lines() {
        if let Some(fn_name) = pub_fn_name(line.trim()) {
            found.insert(fn_name);
        }
    }
}

/// The lowercased name declared by a `pub fn` / `pub async fn` / `pub(crate) fn` line.
fn pub_fn_name(trimmed: &str) -> Option<String> {
    let is_decl = trimmed.starts_with("pub fn ")
        || trimmed.starts_with("pub async fn ")
        || trimmed.starts_with("pub(crate) fn ");
    if !is_decl {
        return None;
    }
    let fn_part = trimmed
        .trim_start_matches("pub async fn ")
        .trim_start_matches("pub(crate) fn ")
        .trim_start_matches("pub fn ");
    let fn_name = fn_part
        .split('(')
        .next()
        .unwrap_or("")
        .split('<')
        .next()
        .unwrap_or("")
        .trim()
        .to_lowercase();
    (!fn_name.is_empty()).then_some(fn_name)
}

// One definition, in the leaf crate every build.rs links (#4369).
pub use build_sha::env_key;

#[cfg(test)]
mod tests {
    #![allow(clippy::all)]
    use super::*;
    /// Helper: write YAML content to a temp file and return the path string.
    fn write_temp_yaml(content: &str) -> (tempfile::TempDir, String) {
        let dir = tempfile::tempdir().expect("create tempdir");
        let path = dir.path().join("binding.yaml");
        std::fs::write(&path, content).expect("write yaml");
        let path_str = path.to_str().unwrap().to_string();
        (dir, path_str)
    }

    /// Minimal valid binding YAML with all-implemented bindings.
    fn yaml_all_implemented() -> String {
        r#"
version: "1.0.0"
target_crate: test_crate
bindings:
  - contract: softmax-v1.yaml
    equation: softmax
    module_path: "test::softmax"
    function: my_softmax
    status: implemented
  - contract: relu-v1.yaml
    equation: relu
    module_path: "test::relu"
    function: my_relu
    status: implemented
"#
        .to_string()
    }

    /// Binding YAML with a partial binding.
    fn yaml_with_partial() -> String {
        r#"
version: "1.0.0"
target_crate: test_crate
bindings:
  - contract: softmax-v1.yaml
    equation: softmax
    module_path: "test::softmax"
    function: my_softmax
    status: implemented
  - contract: relu-v1.yaml
    equation: relu
    module_path: "test::relu"
    function: my_relu
    status: partial
"#
        .to_string()
    }

    /// Binding YAML with a `not_implemented` binding.
    fn yaml_with_not_implemented() -> String {
        r#"
version: "1.0.0"
target_crate: test_crate
bindings:
  - contract: softmax-v1.yaml
    equation: softmax
    module_path: "test::softmax"
    function: my_softmax
    status: implemented
  - contract: gelu-v1.yaml
    equation: gelu
    status: not_implemented
"#
        .to_string()
    }

    /// Binding YAML with a pending binding.
    fn yaml_with_pending() -> String {
        r#"
version: "1.0.0"
target_crate: test_crate
bindings:
  - contract: softmax-v1.yaml
    equation: softmax
    module_path: "test::softmax"
    function: my_softmax
    status: implemented
  - contract: silu-v1.yaml
    equation: silu
    module_path: "test::silu"
    status: pending
"#
        .to_string()
    }

    /// Binding YAML with mixed statuses (implemented + partial + `not_implemented` + pending).
    fn yaml_mixed() -> String {
        r#"
version: "1.0.0"
target_crate: test_crate
bindings:
  - contract: softmax-v1.yaml
    equation: softmax
    module_path: "test::softmax"
    function: my_softmax
    status: implemented
  - contract: relu-v1.yaml
    equation: relu
    module_path: "test::relu"
    function: my_relu
    status: partial
  - contract: gelu-v1.yaml
    equation: gelu
    status: not_implemented
  - contract: silu-v1.yaml
    equation: silu
    status: pending
"#
        .to_string()
    }

    // ── make_env_key tests ──

    /// Parity with the key the macro READS, over a case table, so the
    /// producer's derivation and the consumer's cannot drift (#2699 §4).
    #[test]
    fn env_key_equals_the_key_the_contract_macro_reads() {
        use provable_contracts_macros::contract_env_key;
        let table = [
            (
                env_key("rmsnorm-kernel-v1", "rmsnorm"),
                contract_env_key!("rmsnorm-kernel-v1", "rmsnorm"),
            ),
            (
                env_key("attention-kernel-v1", "scaled_dot_product"),
                contract_env_key!("attention-kernel-v1", "scaled_dot_product"),
            ),
            (env_key("v1.0", "eq.1"), contract_env_key!("v1.0", "eq.1")),
            (
                env_key("mixed-Case.v2", "Eq-x.y"),
                contract_env_key!("mixed-Case.v2", "Eq-x.y"),
            ),
        ];
        for (producer, consumer) in table {
            assert_eq!(producer, consumer);
        }
    }

    #[test]
    fn test_make_env_key_matches_macro_convention() {
        assert_eq!(
            env_key("rmsnorm-kernel-v1", "rmsnorm"),
            "CONTRACT_RMSNORM_KERNEL_V1_RMSNORM"
        );
        assert_eq!(
            env_key("gated-delta-net-v1", "decay"),
            "CONTRACT_GATED_DELTA_NET_V1_DECAY"
        );
    }

    #[test]
    fn make_env_key_with_yaml_extension() {
        assert_eq!(
            env_key("softmax-kernel-v1.yaml", "softmax"),
            "CONTRACT_SOFTMAX_KERNEL_V1_YAML_SOFTMAX"
        );
    }

    #[test]
    fn make_env_key_dots_replaced() {
        assert_eq!(
            env_key("my.contract.v1", "eq.1"),
            "CONTRACT_MY_CONTRACT_V1_EQ_1"
        );
    }

    // ── VerifyResult tests ──

    #[test]
    fn test_verify_result_defaults() {
        let r = VerifyResult {
            bound_count: 0,
            partial_count: 0,
            not_implemented_count: 0,
        };
        assert_eq!(r.bound_count, 0);
        assert_eq!(r.partial_count, 0);
        assert_eq!(r.not_implemented_count, 0);
    }

    #[test]
    fn verify_result_debug_display() {
        let r = VerifyResult {
            bound_count: 5,
            partial_count: 2,
            not_implemented_count: 1,
        };
        let dbg = format!("{r:?}");
        assert!(dbg.contains("bound_count: 5"));
        assert!(dbg.contains("partial_count: 2"));
        assert!(dbg.contains("not_implemented_count: 1"));
    }

    // ── BindingPolicy tests ──

    #[test]
    fn binding_policy_debug() {
        assert_eq!(
            format!("{:?}", BindingPolicy::AllImplemented),
            "AllImplemented"
        );
        assert_eq!(
            format!("{:?}", BindingPolicy::TieredEnforcement),
            "TieredEnforcement"
        );
        assert_eq!(format!("{:?}", BindingPolicy::WarnOnGaps), "WarnOnGaps");
    }

    #[test]
    fn binding_policy_clone_eq() {
        let a = BindingPolicy::AllImplemented;
        let b = a;
        assert_eq!(a, b);

        let c = BindingPolicy::WarnOnGaps;
        assert_ne!(a, c);
    }

    // ── verify_bindings: success paths ──

    #[test]
    fn verify_bindings_all_implemented_all_ok() {
        let (_dir, path) = write_temp_yaml(&yaml_all_implemented());
        let result = verify_bindings(&path, BindingPolicy::AllImplemented);
        assert_eq!(result.bound_count, 2);
        assert_eq!(result.partial_count, 0);
        assert_eq!(result.not_implemented_count, 0);
    }

    #[test]
    fn verify_bindings_warn_on_gaps_all_implemented() {
        let (_dir, path) = write_temp_yaml(&yaml_all_implemented());
        let result = verify_bindings(&path, BindingPolicy::WarnOnGaps);
        assert_eq!(result.bound_count, 2);
        assert_eq!(result.partial_count, 0);
        assert_eq!(result.not_implemented_count, 0);
    }

    #[test]
    fn verify_bindings_tiered_all_implemented() {
        let (_dir, path) = write_temp_yaml(&yaml_all_implemented());
        let result = verify_bindings(&path, BindingPolicy::TieredEnforcement);
        assert_eq!(result.bound_count, 2);
        assert_eq!(result.partial_count, 0);
        assert_eq!(result.not_implemented_count, 0);
    }

    // ── verify_bindings: WarnOnGaps with partial ──

    #[test]
    fn verify_bindings_warn_on_gaps_partial() {
        let (_dir, path) = write_temp_yaml(&yaml_with_partial());
        let result = verify_bindings(&path, BindingPolicy::WarnOnGaps);
        assert_eq!(result.bound_count, 1);
        assert_eq!(result.partial_count, 1);
        assert_eq!(result.not_implemented_count, 0);
    }

    // ── verify_bindings: WarnOnGaps with not_implemented ──

    #[test]
    fn verify_bindings_warn_on_gaps_not_implemented() {
        let (_dir, path) = write_temp_yaml(&yaml_with_not_implemented());
        let result = verify_bindings(&path, BindingPolicy::WarnOnGaps);
        assert_eq!(result.bound_count, 1);
        assert_eq!(result.partial_count, 0);
        assert_eq!(result.not_implemented_count, 1);
    }

    // ── verify_bindings: WarnOnGaps with mixed statuses ──

    #[test]
    fn verify_bindings_warn_on_gaps_mixed() {
        let (_dir, path) = write_temp_yaml(&yaml_mixed());
        let result = verify_bindings(&path, BindingPolicy::WarnOnGaps);
        assert_eq!(result.bound_count, 1);
        assert_eq!(result.partial_count, 1);
        // not_implemented + pending both count as not_implemented_count
        assert_eq!(result.not_implemented_count, 2);
    }

    // ── verify_bindings: TieredEnforcement with partial (warns, doesn't panic) ──

    #[test]
    fn verify_bindings_tiered_partial_warns_but_ok() {
        let (_dir, path) = write_temp_yaml(&yaml_with_partial());
        let result = verify_bindings(&path, BindingPolicy::TieredEnforcement);
        assert_eq!(result.bound_count, 1);
        assert_eq!(result.partial_count, 1);
        assert_eq!(result.not_implemented_count, 0);
    }

    // ── verify_bindings: pending status handling ──

    #[test]
    fn verify_bindings_pending_status_warns() {
        let (_dir, path) = write_temp_yaml(&yaml_with_pending());
        let result = verify_bindings(&path, BindingPolicy::AllImplemented);
        assert_eq!(result.bound_count, 1);
        assert_eq!(result.not_implemented_count, 1); // pending counts here
    }

    #[test]
    fn verify_bindings_pending_with_tiered() {
        let (_dir, path) = write_temp_yaml(&yaml_with_pending());
        let result = verify_bindings(&path, BindingPolicy::TieredEnforcement);
        assert_eq!(result.bound_count, 1);
        assert_eq!(result.not_implemented_count, 1);
    }

    #[test]
    fn verify_bindings_pending_with_warn_on_gaps() {
        let (_dir, path) = write_temp_yaml(&yaml_with_pending());
        let result = verify_bindings(&path, BindingPolicy::WarnOnGaps);
        assert_eq!(result.bound_count, 1);
        assert_eq!(result.not_implemented_count, 1);
    }

    // ── verify_bindings: panic paths ──

    #[test]
    #[should_panic(expected = "CONTRACT BUILD ERROR")]
    fn verify_bindings_all_implemented_panics_on_partial() {
        let (_dir, path) = write_temp_yaml(&yaml_with_partial());
        verify_bindings(&path, BindingPolicy::AllImplemented);
    }

    #[test]
    #[should_panic(expected = "CONTRACT BUILD ERROR")]
    fn verify_bindings_all_implemented_panics_on_not_implemented() {
        let (_dir, path) = write_temp_yaml(&yaml_with_not_implemented());
        verify_bindings(&path, BindingPolicy::AllImplemented);
    }

    #[test]
    #[should_panic(expected = "CONTRACT BUILD ERROR")]
    fn verify_bindings_tiered_panics_on_not_implemented() {
        let (_dir, path) = write_temp_yaml(&yaml_with_not_implemented());
        verify_bindings(&path, BindingPolicy::TieredEnforcement);
    }

    #[test]
    #[should_panic(expected = "Cannot read binding YAML")]
    fn verify_bindings_panics_on_missing_yaml() {
        verify_bindings("/nonexistent/path/binding.yaml", BindingPolicy::WarnOnGaps);
    }

    #[test]
    #[should_panic(expected = "Cannot parse binding YAML")]
    fn verify_bindings_panics_on_invalid_yaml() {
        let (_dir, path) = write_temp_yaml("not: [valid: {{yaml");
        verify_bindings(&path, BindingPolicy::AllImplemented);
    }

    // ── verify_bindings: empty bindings list ──

    #[test]
    fn verify_bindings_empty_bindings() {
        let yaml = r#"
version: "1.0.0"
target_crate: test_crate
bindings: []
"#;
        let (_dir, path) = write_temp_yaml(yaml);
        let result = verify_bindings(&path, BindingPolicy::AllImplemented);
        assert_eq!(result.bound_count, 0);
        assert_eq!(result.partial_count, 0);
        assert_eq!(result.not_implemented_count, 0);
    }

    // ── verify_bindings with real binding file ──

    #[test]
    fn verify_bindings_warn_on_gaps_real_file() {
        let binding_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../contracts/aprender/binding.yaml");
        let result = verify_bindings(binding_path.to_str().unwrap(), BindingPolicy::WarnOnGaps);
        assert!(
            result.bound_count > 0,
            "Should have some implemented bindings"
        );
    }

    // ── verify_bindings: rerun-if-changed with parent directories ──

    #[test]
    fn verify_bindings_handles_nested_path() {
        // Tests the parent/grandparent rerun-if-changed logic
        let dir = tempfile::tempdir().expect("create tempdir");
        let nested = dir.path().join("contracts").join("crate");
        std::fs::create_dir_all(&nested).expect("create nested dirs");
        let yaml_path = nested.join("binding.yaml");
        std::fs::write(&yaml_path, &yaml_all_implemented()).expect("write yaml");
        let result = verify_bindings(yaml_path.to_str().unwrap(), BindingPolicy::AllImplemented);
        assert_eq!(result.bound_count, 2);
    }

    #[test]
    fn verify_bindings_partial_no_module_path() {
        let yaml = r#"
version: "1.0.0"
target_crate: test_crate
bindings:
  - contract: relu-v1.yaml
    equation: relu
    status: partial
"#;
        let (_dir, path) = write_temp_yaml(yaml);
        // WarnOnGaps should show "(?" for missing module_path
        let result = verify_bindings(&path, BindingPolicy::WarnOnGaps);
        assert_eq!(result.partial_count, 1);
    }

    #[test]
    fn verify_bindings_not_implemented_no_module_path() {
        let yaml = r#"
version: "1.0.0"
target_crate: test_crate
bindings:
  - contract: relu-v1.yaml
    equation: relu
    status: not_implemented
"#;
        let (_dir, path) = write_temp_yaml(yaml);
        let result = verify_bindings(&path, BindingPolicy::WarnOnGaps);
        assert_eq!(result.not_implemented_count, 1);
    }

    #[test]
    fn verify_bindings_pending_no_module_path() {
        let yaml = r#"
version: "1.0.0"
target_crate: test_crate
bindings:
  - contract: relu-v1.yaml
    equation: relu
    status: pending
"#;
        let (_dir, path) = write_temp_yaml(yaml);
        let result = verify_bindings(&path, BindingPolicy::WarnOnGaps);
        assert_eq!(result.not_implemented_count, 1);
    }

    // ── verify_source_functions tests ──

    #[test]
    fn verify_source_functions_missing_yaml() {
        let missing = verify_source_functions("/nonexistent/binding.yaml", "src/", false);
        assert!(missing.is_empty());
    }

    #[test]
    fn verify_source_functions_invalid_yaml() {
        let (_dir, path) = write_temp_yaml("not: [valid: {{yaml");
        let missing = verify_source_functions(&path, "src/", false);
        assert!(missing.is_empty());
    }

    /// KZN-RESULT: with `hard_fail`, an unparseable binding YAML must fail the
    /// build. Returning an empty list let a broken binding file pass silently.
    #[test]
    #[should_panic(expected = "verify_source_functions")]
    fn verify_source_functions_hard_fail_panics_on_invalid_yaml() {
        let (_dir, path) = write_temp_yaml("not: [valid: {{yaml");
        verify_source_functions(&path, "src/", true);
    }

    /// KZN-RESULT: with `hard_fail`, an unreadable binding YAML must fail the build.
    #[test]
    #[should_panic(expected = "verify_source_functions")]
    fn verify_source_functions_hard_fail_panics_on_missing_yaml() {
        verify_source_functions("/nonexistent/binding.yaml", "src/", true);
    }

    #[test]
    fn verify_source_functions_no_implemented_bindings() {
        let yaml = r#"
version: "1.0.0"
target_crate: test_crate
bindings:
  - contract: gelu-v1.yaml
    equation: gelu
    status: not_implemented
"#;
        let (_dir, path) = write_temp_yaml(yaml);
        let missing = verify_source_functions(&path, "src/", false);
        assert!(missing.is_empty());
    }

    #[test]
    fn verify_source_functions_all_found() {
        let dir = tempfile::tempdir().expect("create tempdir");

        // Write binding YAML with a function we'll create in source
        let yaml = r#"
version: "1.0.0"
target_crate: test_crate
bindings:
  - contract: softmax-v1.yaml
    equation: softmax
    function: "test_crate::my_softmax"
    status: implemented
  - contract: relu-v1.yaml
    equation: relu
    function: "test_crate::my_relu"
    status: implemented
"#;
        let yaml_path = dir.path().join("binding.yaml");
        std::fs::write(&yaml_path, yaml).expect("write yaml");

        // Write source files with matching pub fn declarations
        let src_dir = dir.path().join("src");
        std::fs::create_dir_all(&src_dir).expect("create src dir");
        std::fs::write(
            src_dir.join("lib.rs"),
            "pub fn my_softmax(x: &[f32]) -> Vec<f32> { vec![] }\npub fn my_relu(x: f32) -> f32 { x }\n",
        )
        .expect("write lib.rs");

        let missing = verify_source_functions(
            yaml_path.to_str().unwrap(),
            src_dir.to_str().unwrap(),
            false,
        );
        assert!(
            missing.is_empty(),
            "All functions should be found: {missing:?}"
        );
    }

    #[test]
    fn verify_source_functions_some_missing() {
        let dir = tempfile::tempdir().expect("create tempdir");

        let yaml = r#"
version: "1.0.0"
target_crate: test_crate
bindings:
  - contract: softmax-v1.yaml
    equation: softmax
    function: "test_crate::my_softmax"
    status: implemented
  - contract: silu-v1.yaml
    equation: silu
    function: "test_crate::my_silu"
    status: implemented
"#;
        let yaml_path = dir.path().join("binding.yaml");
        std::fs::write(&yaml_path, yaml).expect("write yaml");

        // Only provide my_softmax, not my_silu
        let src_dir = dir.path().join("src");
        std::fs::create_dir_all(&src_dir).expect("create src dir");
        std::fs::write(
            src_dir.join("lib.rs"),
            "pub fn my_softmax(x: &[f32]) -> Vec<f32> { vec![] }\n",
        )
        .expect("write lib.rs");

        let missing = verify_source_functions(
            yaml_path.to_str().unwrap(),
            src_dir.to_str().unwrap(),
            false,
        );
        assert_eq!(missing.len(), 1);
        assert!(missing.contains(&"my_silu".to_string()));
    }

    #[test]
    #[should_panic(expected = "verify_source_functions")]
    fn verify_source_functions_hard_fail_panics() {
        let dir = tempfile::tempdir().expect("create tempdir");

        let yaml = r#"
version: "1.0.0"
target_crate: test_crate
bindings:
  - contract: missing-v1.yaml
    equation: missing
    function: "test_crate::nonexistent_function"
    status: implemented
"#;
        let yaml_path = dir.path().join("binding.yaml");
        std::fs::write(&yaml_path, yaml).expect("write yaml");

        let src_dir = dir.path().join("src");
        std::fs::create_dir_all(&src_dir).expect("create src dir");
        std::fs::write(src_dir.join("lib.rs"), "pub fn other() {}\n").expect("write lib.rs");

        verify_source_functions(
            yaml_path.to_str().unwrap(),
            src_dir.to_str().unwrap(),
            true, // hard_fail = true
        );
    }

    #[test]
    fn verify_source_functions_nonexistent_src_dir() {
        let dir = tempfile::tempdir().expect("create tempdir");

        let yaml = r#"
version: "1.0.0"
target_crate: test_crate
bindings:
  - contract: softmax-v1.yaml
    equation: softmax
    function: "test_crate::softmax"
    status: implemented
"#;
        let yaml_path = dir.path().join("binding.yaml");
        std::fs::write(&yaml_path, yaml).expect("write yaml");

        // Point to a src_dir that doesn't exist
        let missing = verify_source_functions(
            yaml_path.to_str().unwrap(),
            "/tmp/nonexistent_src_dir_test_provable",
            false,
        );
        // Function should be missing since src_dir doesn't exist
        assert!(!missing.is_empty());
    }

    #[test]
    fn verify_source_functions_skips_not_implemented() {
        let dir = tempfile::tempdir().expect("create tempdir");

        let yaml = r#"
version: "1.0.0"
target_crate: test_crate
bindings:
  - contract: gelu-v1.yaml
    equation: gelu
    function: "test_crate::gelu"
    status: not_implemented
  - contract: silu-v1.yaml
    equation: silu
    function: "test_crate::silu"
    status: partial
"#;
        let yaml_path = dir.path().join("binding.yaml");
        std::fs::write(&yaml_path, yaml).expect("write yaml");

        let src_dir = dir.path().join("src");
        std::fs::create_dir_all(&src_dir).expect("create src dir");
        std::fs::write(src_dir.join("lib.rs"), "").expect("write empty lib.rs");

        // Only implemented bindings are checked
        let missing = verify_source_functions(
            yaml_path.to_str().unwrap(),
            src_dir.to_str().unwrap(),
            false,
        );
        assert!(
            missing.is_empty(),
            "Non-implemented bindings should be skipped"
        );
    }

    #[test]
    fn verify_source_functions_no_function_field() {
        let dir = tempfile::tempdir().expect("create tempdir");

        let yaml = r#"
version: "1.0.0"
target_crate: test_crate
bindings:
  - contract: softmax-v1.yaml
    equation: softmax
    status: implemented
"#;
        let yaml_path = dir.path().join("binding.yaml");
        std::fs::write(&yaml_path, yaml).expect("write yaml");

        // No function field means nothing to check
        let missing = verify_source_functions(yaml_path.to_str().unwrap(), "/tmp/whatever", false);
        assert!(missing.is_empty());
    }

    #[test]
    fn verify_source_functions_many_missing_truncates() {
        let dir = tempfile::tempdir().expect("create tempdir");

        // Create > 10 implemented bindings so the output truncation triggers
        let mut bindings = String::new();
        for i in 0..15 {
            bindings.push_str(&format!(
                r#"  - contract: fn{i}-v1.yaml
    equation: fn{i}
    function: "test_crate::missing_fn_{i}"
    status: implemented
"#
            ));
        }
        let yaml = format!(
            r#"
version: "1.0.0"
target_crate: test_crate
bindings:
{bindings}"#
        );
        let yaml_path = dir.path().join("binding.yaml");
        std::fs::write(&yaml_path, &yaml).expect("write yaml");

        let src_dir = dir.path().join("src");
        std::fs::create_dir_all(&src_dir).expect("create src dir");
        std::fs::write(src_dir.join("lib.rs"), "").expect("write empty lib.rs");

        let missing = verify_source_functions(
            yaml_path.to_str().unwrap(),
            src_dir.to_str().unwrap(),
            false,
        );
        assert_eq!(missing.len(), 15);
    }

    // ── scan_source_fns tests ──

    #[test]
    fn scan_source_fns_empty_dir() {
        let dir = tempfile::tempdir().expect("create tempdir");
        let mut found = std::collections::HashSet::new();
        scan_source_fns(dir.path(), &mut found);
        assert!(found.is_empty());
    }

    #[test]
    fn scan_source_fns_finds_pub_fn() {
        let dir = tempfile::tempdir().expect("create tempdir");
        std::fs::write(
            dir.path().join("lib.rs"),
            "pub fn my_function(x: i32) -> i32 { x }\n",
        )
        .expect("write");
        let mut found = std::collections::HashSet::new();
        scan_source_fns(dir.path(), &mut found);
        assert!(found.contains("my_function"));
    }

    #[test]
    fn scan_source_fns_finds_pub_async_fn() {
        let dir = tempfile::tempdir().expect("create tempdir");
        std::fs::write(
            dir.path().join("lib.rs"),
            "pub async fn fetch_data() -> Vec<u8> { vec![] }\n",
        )
        .expect("write");
        let mut found = std::collections::HashSet::new();
        scan_source_fns(dir.path(), &mut found);
        assert!(found.contains("fetch_data"));
    }

    #[test]
    fn scan_source_fns_finds_pub_crate_fn() {
        let dir = tempfile::tempdir().expect("create tempdir");
        std::fs::write(
            dir.path().join("lib.rs"),
            "pub(crate) fn internal_helper() {}\n",
        )
        .expect("write");
        let mut found = std::collections::HashSet::new();
        scan_source_fns(dir.path(), &mut found);
        assert!(found.contains("internal_helper"));
    }

    #[test]
    fn scan_source_fns_ignores_private_fn() {
        let dir = tempfile::tempdir().expect("create tempdir");
        std::fs::write(dir.path().join("lib.rs"), "fn private_function() {}\n").expect("write");
        let mut found = std::collections::HashSet::new();
        scan_source_fns(dir.path(), &mut found);
        assert!(found.is_empty());
    }

    #[test]
    fn scan_source_fns_skips_non_rs_files() {
        let dir = tempfile::tempdir().expect("create tempdir");
        std::fs::write(
            dir.path().join("data.txt"),
            "pub fn should_be_ignored() {}\n",
        )
        .expect("write");
        let mut found = std::collections::HashSet::new();
        scan_source_fns(dir.path(), &mut found);
        assert!(found.is_empty());
    }

    #[test]
    fn scan_source_fns_recursive() {
        let dir = tempfile::tempdir().expect("create tempdir");
        let subdir = dir.path().join("submod");
        std::fs::create_dir_all(&subdir).expect("create subdir");
        std::fs::write(subdir.join("inner.rs"), "pub fn nested_function() {}\n").expect("write");
        let mut found = std::collections::HashSet::new();
        scan_source_fns(dir.path(), &mut found);
        assert!(found.contains("nested_function"));
    }

    #[test]
    fn scan_source_fns_skips_target_dir() {
        let dir = tempfile::tempdir().expect("create tempdir");
        let target_dir = dir.path().join("target");
        std::fs::create_dir_all(&target_dir).expect("create target dir");
        std::fs::write(
            target_dir.join("generated.rs"),
            "pub fn should_be_skipped() {}\n",
        )
        .expect("write");
        let mut found = std::collections::HashSet::new();
        scan_source_fns(dir.path(), &mut found);
        assert!(found.is_empty());
    }

    #[test]
    fn scan_source_fns_skips_git_dir() {
        let dir = tempfile::tempdir().expect("create tempdir");
        let git_dir = dir.path().join(".git");
        std::fs::create_dir_all(&git_dir).expect("create .git dir");
        std::fs::write(git_dir.join("hook.rs"), "pub fn should_be_skipped() {}\n").expect("write");
        let mut found = std::collections::HashSet::new();
        scan_source_fns(dir.path(), &mut found);
        assert!(found.is_empty());
    }

    #[test]
    fn scan_source_fns_handles_generic_fn() {
        let dir = tempfile::tempdir().expect("create tempdir");
        std::fs::write(
            dir.path().join("lib.rs"),
            "pub fn generic_fn<T: Clone>(x: T) -> T { x }\n",
        )
        .expect("write");
        let mut found = std::collections::HashSet::new();
        scan_source_fns(dir.path(), &mut found);
        assert!(found.contains("generic_fn"));
    }

    #[test]
    fn scan_source_fns_case_insensitive() {
        let dir = tempfile::tempdir().expect("create tempdir");
        std::fs::write(dir.path().join("lib.rs"), "pub fn MyMixedCase() {}\n").expect("write");
        let mut found = std::collections::HashSet::new();
        scan_source_fns(dir.path(), &mut found);
        assert!(found.contains("mymixedcase"), "should be lowercased");
    }

    #[test]
    fn scan_source_fns_multiple_fns_one_file() {
        let dir = tempfile::tempdir().expect("create tempdir");
        std::fs::write(
            dir.path().join("lib.rs"),
            "pub fn alpha() {}\npub fn beta() {}\npub async fn gamma() {}\n",
        )
        .expect("write");
        let mut found = std::collections::HashSet::new();
        scan_source_fns(dir.path(), &mut found);
        assert!(found.contains("alpha"));
        assert!(found.contains("beta"));
        assert!(found.contains("gamma"));
        assert_eq!(found.len(), 3);
    }

    #[test]
    fn scan_source_fns_nonexistent_dir() {
        let mut found = std::collections::HashSet::new();
        scan_source_fns(
            Path::new("/tmp/nonexistent_dir_test_provable_xyz"),
            &mut found,
        );
        assert!(found.is_empty());
    }

    // ── verify_bindings: partial with module_path set ──

    #[test]
    #[should_panic(expected = "status 'partial'")]
    fn verify_bindings_all_implemented_partial_with_module_path() {
        let yaml = r#"
version: "1.0.0"
target_crate: test_crate
bindings:
  - contract: relu-v1.yaml
    equation: relu
    module_path: "test::relu"
    function: my_relu
    status: partial
"#;
        let (_dir, path) = write_temp_yaml(yaml);
        verify_bindings(&path, BindingPolicy::AllImplemented);
    }

    #[test]
    #[should_panic(expected = "status 'not_implemented'")]
    fn verify_bindings_all_implemented_not_impl_with_module_path() {
        let yaml = r#"
version: "1.0.0"
target_crate: test_crate
bindings:
  - contract: relu-v1.yaml
    equation: relu
    module_path: "test::relu"
    function: my_relu
    status: not_implemented
"#;
        let (_dir, path) = write_temp_yaml(yaml);
        verify_bindings(&path, BindingPolicy::AllImplemented);
    }

    #[test]
    #[should_panic(expected = "status 'not_implemented'")]
    fn verify_bindings_tiered_not_impl_with_module_path() {
        let yaml = r#"
version: "1.0.0"
target_crate: test_crate
bindings:
  - contract: relu-v1.yaml
    equation: relu
    module_path: "test::relu"
    function: my_relu
    status: not_implemented
"#;
        let (_dir, path) = write_temp_yaml(yaml);
        verify_bindings(&path, BindingPolicy::TieredEnforcement);
    }

    // ── verify_bindings: path with no parent (edge case) ──

    #[test]
    #[should_panic(expected = "Cannot read binding YAML")]
    fn verify_bindings_bare_filename() {
        // A bare filename with no directory separators
        verify_bindings("nonexistent.yaml", BindingPolicy::WarnOnGaps);
    }

    // ── #4369: no build.rs hand-rolls the key ──

    /// A line of a build.rs that builds a `CONTRACT_<C>_<E>` key itself
    /// instead of calling `env_key`: a format string that interpolates
    /// straight after `CONTRACT_`, or a `"CONTRACT_"` prefix to concatenate
    /// onto. Fixed names (`CONTRACT_BINDING_SOURCE=none`) and comments pass.
    fn hand_rolls_contract_key(line: &str) -> bool {
        let code = line.trim_start();
        !code.starts_with("//") && (code.contains("CONTRACT_{") || code.contains("\"CONTRACT_\""))
    }

    #[test]
    fn hand_rolled_key_detector_case_table() {
        let must_match = [
            r#"let var = format!("CONTRACT_{stem}_{eq}");"#,
            r#"    "CONTRACT_{}_{}","#,
            r#"let k = format!("CONTRACT_{su}_{eu}");"#,
            r#"let k = "CONTRACT_".to_string() + &stem;"#,
            r#"println!("cargo:rustc-env=CONTRACT_{stem}_{eq}={}", s);"#,
        ];
        let must_not_match = [
            r#"println!("cargo:rustc-env=CONTRACT_BINDING_SOURCE=none");"#,
            r#"println!("cargo:rustc-env=CONTRACT_TOTAL={total}");"#,
            r#"let var = provable_contracts::build_helper::env_key(c, e);"#,
            r#"let var = build_sha::env_key(c, e);"#,
            r#"println!("cargo:rustc-env={k}_PRE_COUNT={}", n);"#,
            r#"//   CONTRACT_{STEM}_{EQ}=<status>"#,
            r#"/// `"x.yaml"` → `"CONTRACT_{}_{}"`"#,
        ];
        for l in must_match {
            assert!(hand_rolls_contract_key(l), "must match: {l}");
        }
        for l in must_not_match {
            assert!(!hand_rolls_contract_key(l), "must not match: {l}");
        }
    }

    /// Every build.rs in the workspace builds its keys with `env_key` (#4369).
    /// A hand-rolled copy that drifts from the macro's format binds nothing,
    /// silently (#2699 §4). Outside the workspace (a packaged crate) there is
    /// no tree to scan and the test says so rather than passing on zero files.
    #[test]
    fn no_build_rs_hand_rolls_the_contract_key() {
        let crates = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let root = crates.join("..");
        if !root.join("Cargo.toml").exists() || !crates.join("aprender-core").exists() {
            eprintln!("SKIP: not in the aprender workspace (packaged crate)");
            return;
        }
        let mut scanned = Vec::new();
        let mut offenders = Vec::new();
        let mut files = vec![root.join("build.rs")];
        for e in std::fs::read_dir(&crates).expect("read crates/") {
            files.push(e.expect("dir entry").path().join("build.rs"));
        }
        for f in files.into_iter().filter(|f| f.is_file()) {
            let src = std::fs::read_to_string(&f).expect("read build.rs");
            for (i, l) in src.lines().enumerate() {
                if hand_rolls_contract_key(l) {
                    offenders.push(format!("{}:{}: {}", f.display(), i + 1, l.trim()));
                }
            }
            scanned.push(f);
        }
        // 12 producers existed when this guard was written; a scan of fewer
        // build.rs files than that is looking in the wrong place.
        assert!(
            scanned.len() >= 12,
            "scanned only {} build.rs files",
            scanned.len()
        );
        assert!(
            offenders.is_empty(),
            "build.rs hand-rolls a CONTRACT_* key; call build_sha::env_key \
             (after trimming \".yaml\"):\n{}",
            offenders.join("\n")
        );
    }

    /// Every producer reads its binding from THIS repo's `contracts/<name>/`
    /// (#4369). The old `../../../provable-contracts/contracts/<name>/` path
    /// resolved only on a checkout with the pre-monorepo sibling beside it, so
    /// worktrees and CI built with `CONTRACT_BINDING_SOURCE=none` and nothing
    /// was enforced, while the one main checkout enforced a stale copy.
    #[test]
    fn producer_bindings_are_in_tree() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        if !root.join("crates/aprender-core").exists() {
            eprintln!("SKIP: not in the aprender workspace (packaged crate)");
            return;
        }
        let producers = [
            ("aprender-compute", "trueno"),
            ("aprender-core", "aprender"),
            ("aprender-db", "trueno-db"),
            ("aprender-orchestrate", "batuta"),
            ("aprender-present-cli", "presentar"),
            ("aprender-present-core", "presentar"),
            ("aprender-rag", "trueno-rag"),
            ("aprender-serve", "realizar"),
            ("aprender-simulate", "simular"),
            ("aprender-train", "entrenar"),
        ];
        let mut bad = Vec::new();
        for (krate, name) in producers {
            let build = root.join("crates").join(krate).join("build.rs");
            let src = std::fs::read_to_string(&build).expect("read producer build.rs");
            let want = format!("\"../../contracts/{name}/binding.yaml\"");
            if !src.contains(&want) {
                bad.push(format!("{krate}/build.rs does not read {want}"));
            }
            // Per statement: a sibling path joined onto binding.yaml. Other
            // sibling reads (serve's arch-requirements codegen) are out of scope.
            let sibling_binding = |st: &str| {
                (st.contains("join(\"provable-contracts\")")
                    || st.contains("provable-contracts/contracts/"))
                    && st.contains("binding.yaml")
            };
            if src.split(';').any(sibling_binding) {
                bad.push(format!(
                    "{krate}/build.rs still reads binding.yaml from the sibling provable-contracts"
                ));
            }
            if !root
                .join("contracts")
                .join(name)
                .join("binding.yaml")
                .is_file()
            {
                bad.push(format!("contracts/{name}/binding.yaml is missing"));
            }
        }
        assert!(
            bad.is_empty(),
            "producer bindings not in-tree:\n{}",
            bad.join("\n")
        );
    }
}
