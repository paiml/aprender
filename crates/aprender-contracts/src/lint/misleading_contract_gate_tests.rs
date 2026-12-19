use super::*;
use crate::lint::rules::find_rule;

#[test]
fn rule_pv_axm_04_is_registered() {
    let rule = find_rule("PV-AXM-04").expect("PV-AXM-04 must be in RULES");
    assert_eq!(rule.default_severity, RuleSeverity::Error);
}

#[test]
fn detects_ensures_early_return_and_try() {
    let src = r#"
#[ensures(ret >= 0)]
fn bad_ret(x: i32) -> i32 {
    if x < 0 { return -1; }
    x
}

#[ensures(ret.is_ok())]
fn bad_try(x: Option<i32>) -> Result<i32, ()> {
    let v = x.ok_or(())?;
    Ok(v)
}

#[ensures(ret.is_ok())]
fn bad_both(x: Option<i32>) -> Result<i32, ()> {
    if x.is_none() { return Err(()); }
    Ok(x.ok_or(())?)
}

#[ensures(ret >= 0)]
fn clean_with_nested_closure(x: i32) -> i32 {
    let f = |v: i32| { if v < 0 { return 0; } v };
    fn helper(v: i32) -> i32 { if v < 0 { return 0; } v }
    f(helper(x))
}

fn plain_early_return(x: i32) -> i32 {
    if x < 0 { return 0; }
    x
}
"#;
    let findings = scan_rust_misleading(src, "src/lib.rs");
    assert_eq!(findings.len(), 3, "findings: {findings:?}");
    assert!(findings[0].message.contains("bad_ret"));
    assert!(findings[0].message.contains("early `return`"));
    assert!(findings[1].message.contains("bad_try"));
    assert!(findings[1].message.contains("`?` operator"));
    assert!(findings[2].message.contains("bad_both"));
    assert!(findings[2].message.contains("early `return` and `?`"));
}

#[test]
fn detects_invariant_on_impl_method() {
    let src = r#"
struct Counter(i32);
impl Counter {
    #[invariant(self.0 >= 0)]
    fn dec(&mut self, n: i32) {
        if n == 0 { return; }
        self.0 -= n;
    }
}
"#;
    let findings = scan_rust_misleading(src, "src/counter.rs");
    assert_eq!(findings.len(), 1);
    assert!(findings[0].message.contains("dec"));
}

#[test]
fn detects_non_repr_c_ffi_structs_and_allows_repr_c_or_transparent() {
    let src = r#"
struct BadBuf { len: usize }
#[repr(C)]
struct GoodC { len: usize }
#[repr(transparent)]
struct GoodTrans(usize);

pub extern "C" fn take_bad(p: *const BadBuf) -> GoodC { GoodC { len: 0 } }
pub extern "C-unwind" fn ret_bad() -> BadBuf { BadBuf { len: 0 } }
pub extern "C" fn take_good(a: *const GoodC, b: GoodTrans) {}
pub extern "Rust" fn rust_abi(x: BadBuf) -> BadBuf { x }

extern "C" {
    fn foreign_bad(p: *mut BadBuf);
    fn foreign_good(p: *mut GoodC);
}
"#;
    let findings = scan_rust_misleading(src, "src/ffi.rs");
    assert_eq!(findings.len(), 3, "findings: {findings:?}");
    assert!(findings[0].message.contains("take_bad") && findings[0].message.contains("BadBuf"));
    assert!(findings[1].message.contains("ret_bad") && findings[1].message.contains("BadBuf"));
    assert!(findings[2].message.contains("foreign_bad") && findings[2].message.contains("BadBuf"));
}

#[test]
fn yaml_tautology_classifier_and_scanner() {
    assert!(is_yaml_tautology("true"));
    assert!(is_yaml_tautology(" TRUE "));
    assert!(is_yaml_tautology("x == x"));
    assert!(is_yaml_tautology("1 == 1"));
    assert!(is_yaml_tautology("out >= out"));
    assert!(is_yaml_tautology("len(y) <= len(y)"));
    assert!(!is_yaml_tautology(" == "));
    assert!(!is_yaml_tautology("x == y"));
    assert!(!is_yaml_tautology("x == x == x"));
    assert!(!is_yaml_tautology("sum(y) == 1.0"));

    let yaml = "equations:\n  s:\n    invariants:\n      - \"x == x\"\n      - \"sum(y) == 1.0\"\n    postconditions: []\n";
    let findings = scan_yaml_misleading(yaml, "contracts/t.yaml");
    assert_eq!(findings.len(), 2, "findings: {findings:?}");
    assert!(findings
        .iter()
        .any(|f| f.severity == RuleSeverity::Error && f.message.contains("x == x")));
    assert!(findings.iter().any(
        |f| f.severity == RuleSeverity::Warning && f.message.contains("empty `postconditions`")
    ));

    let bad = scan_yaml_misleading("equations: [unclosed", "contracts/bad.yaml");
    assert_eq!(bad.len(), 1);
    assert_eq!(bad[0].severity, RuleSeverity::Error);
}

#[test]
fn run_gate_aggregates_rust_and_yaml_and_wires_named_gate() {
    let dir = tempfile::tempdir().unwrap();
    let bad = dir.path().join("bad.rs");
    let ok = dir.path().join("ok.rs");
    let ym = dir.path().join("c.yaml");
    std::fs::write(
        &bad,
        "#[ensures(r > 0)]\nfn f(x: i32) -> i32 { if x < 0 { return 0; } x }\n",
    )
    .unwrap();
    std::fs::write(&ok, "fn ok() -> i32 { 1 }\n").unwrap();
    std::fs::write(&ym, "equations:\n  e:\n    postconditions: []\n").unwrap();

    let (gate, findings) =
        run_misleading_contract_gate(&[bad.as_path(), ok.as_path()], &[ym.as_path()]);
    assert!(!gate.passed);
    assert_eq!(findings.len(), 2);
    match &gate.detail {
        GateDetail::Validate {
            contracts,
            errors,
            warnings,
            error_messages,
        } => {
            assert_eq!(*contracts, 3);
            assert_eq!(*errors, 1);
            assert_eq!(*warnings, 1);
            assert_eq!(error_messages, &vec![findings[0].message.clone()]);
        }
        _ => panic!("expected GateDetail::Validate"),
    }

    let (ok_gate, ok_findings) = run_misleading_contract_gate(&[ok.as_path()], &[ym.as_path()]);
    assert!(ok_gate.passed);
    assert_eq!(ok_findings.len(), 1);

    let missing = dir.path().join("missing.rs");
    let broken = dir.path().join("broken.rs");
    std::fs::write(&broken, "fn unclosed( {").unwrap();
    let (fail_gate, fail_findings) =
        run_misleading_contract_gate(&[missing.as_path(), broken.as_path()], &[]);
    assert!(!fail_gate.passed);
    assert_eq!(fail_findings.len(), 2);

    match crate::lint::run_named_gate(dir.path(), GATE) {
        crate::lint::NamedGateOutcome::Ran { result, findings } => {
            assert_eq!(result.name, GATE);
            assert!(!result.passed);
            assert!(findings.len() >= 3, "findings: {findings:?}");
        }
        _ => panic!("expected NamedGateOutcome::Ran"),
    }
}

#[test]
fn scans_inline_mod_trait_defaults_yaml_bool_scalar_and_sibling_src() {
    let rs = r#"
mod inner {
    #[ensures(ret >= 0)]
    fn mod_bad(x: i32) -> i32 { if x < 0 { return -1; } x }
}
trait T {
    #[ensures(ret >= 0)]
    fn trait_bad(&self, x: i32) -> i32 { if x < 0 { return -1; } x }
}
fn outer() {
    #[ensures(ret >= 0)]
    fn nested_bad(x: i32) -> i32 { if x < 0 { return -1; } x }
}
struct BadGeneric { x: i32 }
pub extern "C" fn take_opt(v: Option<BadGeneric>) {}
"#;
    let rf = scan_rust_misleading(rs, "src/mod_trait.rs");
    assert_eq!(rf.len(), 4, "rf: {rf:?}");

    let ym = "equations:\n  - postconditions: true\n  - invariants:\n      - expr: \"x == x\"\n";
    let yf = scan_yaml_misleading(ym, "contracts/bool_scalar.yaml");
    assert_eq!(yf.len(), 2, "yf: {yf:?}");

    let dir = tempfile::tempdir().unwrap();
    let cdir = dir.path().join("contracts");
    let sdir = dir.path().join("src");
    std::fs::create_dir_all(&cdir).unwrap();
    std::fs::create_dir_all(&sdir).unwrap();
    std::fs::write(
        cdir.join("ok.yaml"),
        "equations:\n  e:\n    postconditions:\n      - \"y > 0\"\n",
    )
    .unwrap();
    std::fs::write(sdir.join("bad.rs"), rs).unwrap();
    let (gate, findings) = run_misleading_contract_dir_gate(&cdir);
    assert!(!gate.passed);
    assert_eq!(findings.len(), 4, "dir findings: {findings:?}");
}

#[test]
fn catches_bare_fn_tuple_ffi_macro_exit_cfg_attr_trait_ffi_and_dup_struct_across_mods() {
    let rs = r#"
mod a { pub struct Dup { x: i32 } }
mod b { #[repr(C)] pub struct Dup { x: i32 } }
pub extern "C" fn cb_and_tup(f: extern "C" fn(Dup), t: (Dup, i32)) {}

#[cfg_attr(debug_assertions, ensures(ret >= 0))]
fn macro_exit(x: i32) -> i32 {
    my_mac!(if x < 0 { return -1; });
    x
}

trait FfiTrait {
    extern "C" fn trait_ffi(d: Dup) {}
}
"#;
    let findings = scan_rust_misleading(rs, "src/adv4.rs");
    assert_eq!(findings.len(), 4, "findings: {findings:?}");
    assert!(findings.iter().any(|f| f.message.contains("macro_exit")));
    assert!(findings.iter().any(|f| f.message.contains("trait_ffi")));
    assert_eq!(
        findings
            .iter()
            .filter(|f| f.message.contains("cb_and_tup"))
            .count(),
        2
    );
}

#[test]
fn kills_macro_try_cfg_attr_invariant_barefn_ret_impl_ffi_and_async_skip() {
    let rs = r#"
struct NonRepr { x: i32 }
pub extern "C" fn ret_cb(f: extern "C" fn() -> NonRepr) {}

struct Holder(i32);
impl Holder {
    pub extern "C" fn impl_ffi(x: NonRepr) {}

    #[cfg_attr(debug_assertions, invariant(self.0 >= 0))]
    fn cfg_inv(&mut self) {
        if self.0 == 0 { return; }
        self.0 -= 1;
    }
}

#[ensures(ret.is_ok())]
fn macro_try_fn(x: Option<i32>) -> Result<i32, ()> {
    my_mac!(x.ok_or(())?);
    Ok(1)
}

#[ensures(ret >= 0)]
fn async_block_skipped() -> i32 {
    let _fut = async { return -1; };
    5
}
"#;
    let findings = scan_rust_misleading(rs, "src/mutants.rs");
    assert_eq!(findings.len(), 4, "findings: {findings:?}");
    assert!(findings.iter().any(|f| f.message.contains("ret_cb")));
    assert!(findings.iter().any(|f| f.message.contains("impl_ffi")));
    assert!(findings.iter().any(|f| f.message.contains("cfg_inv")));
    assert!(findings
        .iter()
        .any(|f| f.message.contains("macro_try_fn") && f.message.contains("`?` operator")));
    assert!(!findings
        .iter()
        .any(|f| f.message.contains("async_block_skipped")));
}

#[test]
fn dir_gate_scans_crates_workspace_and_skips_target_dir() {
    let dir = tempfile::tempdir().unwrap();
    let cdir = dir.path().join("contracts");
    let crate_src = dir.path().join("crates/demo/src");
    let target_dir = dir.path().join("crates/demo/target");
    std::fs::create_dir_all(&cdir).unwrap();
    std::fs::create_dir_all(&crate_src).unwrap();
    std::fs::create_dir_all(&target_dir).unwrap();
    std::fs::write(
        cdir.join("ok.yaml"),
        "equations:\n  e:\n    postconditions:\n      - \"y > 0\"\n",
    )
    .unwrap();
    std::fs::write(
        crate_src.join("lib.rs"),
        "#[ensures(ret >= 0)]\nfn bad_in_crate(x: i32) -> i32 { if x < 0 { return -1; } x }\n",
    )
    .unwrap();
    std::fs::write(
        target_dir.join("ignored.rs"),
        "#[ensures(ret >= 0)]\nfn bad_in_target(x: i32) -> i32 { if x < 0 { return -1; } x }\n",
    )
    .unwrap();

    let (gate, findings) = run_misleading_contract_dir_gate(&cdir);
    assert!(!gate.passed);
    assert_eq!(findings.len(), 1, "findings: {findings:?}");
    assert!(findings[0].message.contains("bad_in_crate"));

    // Fallback when neither sibling src/ nor crates/ exists: scans .rs inside contract_dir.
    let solo = tempfile::tempdir().unwrap();
    let solo_cdir = solo.path().join("contracts");
    std::fs::create_dir_all(&solo_cdir).unwrap();
    std::fs::write(
        solo_cdir.join("bad.rs"),
        "#[ensures(ret >= 0)]\nfn bad_fallback(x: i32) -> i32 { if x < 0 { return -1; } x }\n",
    )
    .unwrap();
    let (fb_gate, fb_findings) = run_misleading_contract_dir_gate(&solo_cdir);
    assert!(!fb_gate.passed);
    assert_eq!(fb_findings.len(), 1, "fallback findings: {fb_findings:?}");
    assert!(fb_findings[0].message.contains("bad_fallback"));

    // Unreadable directory error arm in collect_rs_files must fail closed with Error severity.
    let not_a_dir = solo_cdir.join("bad.rs");
    let mut rs_out = Vec::new();
    let mut rs_errs = Vec::new();
    collect_rs_files(&not_a_dir, &mut rs_out, &mut rs_errs);
    assert_eq!(
        rs_errs.len(),
        1,
        "expected unreadable dir finding: {rs_errs:?}"
    );
    assert_eq!(rs_errs[0].severity, RuleSeverity::Error);
    assert_eq!(rs_errs[0].rule_id, RULE_ID);
    assert!(rs_errs[0].message.contains("unreadable directory"));

    // Unconditional propagation test (works regardless of euid / DAC_OVERRIDE).
    let (mut ok_gate, mut ok_findings) = run_misleading_contract_gate(&[], &[]);
    assert!(ok_gate.passed);
    merge_dir_errs(&mut ok_gate, &mut ok_findings, Vec::new());
    assert!(ok_gate.passed);
    assert!(ok_findings.is_empty());
    merge_dir_errs(&mut ok_gate, &mut ok_findings, rs_errs);
    assert!(!ok_gate.passed);
    assert_eq!(ok_gate.verdict, Verdict::from_gate(false, false));
    assert_eq!(ok_findings.len(), 1);
    assert_eq!(ok_findings[0].severity, RuleSeverity::Error);
    assert!(ok_findings[0].message.contains("unreadable directory"));
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let locked_ws = tempfile::tempdir().unwrap();
        let lc = locked_ws.path().join("contracts");
        let ls = locked_ws.path().join("src/locked");
        std::fs::create_dir_all(&lc).unwrap();
        std::fs::create_dir_all(&ls).unwrap();
        std::fs::set_permissions(&ls, std::fs::Permissions::from_mode(0o000)).unwrap();
        let enforced = std::fs::read_dir(&ls).is_err();
        let (lg, lf) = run_misleading_contract_dir_gate(&lc);
        std::fs::set_permissions(&ls, std::fs::Permissions::from_mode(0o755)).unwrap();
        if enforced {
            assert!(!lg.passed);
            assert!(lf.iter().any(|f| {
                f.severity == RuleSeverity::Error && f.message.contains("unreadable directory")
            }));
        } else {
            eprintln!("skipping chmod 000 dir-gate assertion (running with DAC_OVERRIDE / euid 0)");
        }
    }
}
