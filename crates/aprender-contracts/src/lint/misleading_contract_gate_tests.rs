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

extern "Rust" {
    fn rust_abi_ok(b: NonRepr);
}

fn plain_ok(_p: NonRepr) {}

struct PlainHolder;
impl PlainHolder {
    fn normal_impl(_p: NonRepr) {}
}

trait PlainTrait {
    fn normal_trait(_p: NonRepr) {}
}

#[cfg_attr(feature = "extra", allow(unused))]
fn cfg_non_contract(x: i32) -> i32 {
    if x < 0 {
        return 0;
    }
    x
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
    assert!(!findings.iter().any(|f| f.message.contains("rust_abi_ok")));
    assert!(!findings.iter().any(|f| f.message.contains("plain_ok")));
    assert!(!findings.iter().any(|f| f.message.contains("normal_impl")));
    assert!(!findings.iter().any(|f| f.message.contains("normal_trait")));
    assert!(!findings
        .iter()
        .any(|f| f.message.contains("cfg_non_contract")));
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

    // Root-independent, deterministic ENOTDIR through the REAL public dir-gate entrypoint:
    // placing a regular file at `root/src` causes `collect_rs_files` to fail with ENOTDIR at any euid;
    // adding a YAML warning finding (`Warning` severity) alongside it pins `*errors = em.len()` vs `findings.len()`.
    let enotdir_ws = tempfile::tempdir().unwrap();
    let ec = enotdir_ws.path().join("contracts");
    std::fs::create_dir_all(&ec).unwrap();
    std::fs::write(
        ec.join("warn.yaml"),
        "equations:\n  e1:\n    postconditions: []\n",
    )
    .unwrap();
    std::fs::write(enotdir_ws.path().join("src"), b"not a directory").unwrap();
    let (eg, ef) = run_misleading_contract_dir_gate(&ec);
    assert!(!eg.passed);
    assert_eq!(eg.verdict, Verdict::from_gate(false, false));
    match &eg.detail {
        crate::lint::GateDetail::Validate {
            errors,
            error_messages,
            ..
        } => {
            assert_eq!(*errors, 1);
            assert_eq!(error_messages.len(), 1);
            assert!(error_messages[0].contains("unreadable directory"));
        }
        other => panic!("expected GateDetail::Validate, got: {other:?}"),
    }
    assert_eq!(
        ef.len(),
        2,
        "expected 1 Warning + 1 ENOTDIR Error through dir gate: {ef:?}"
    );
    let enotdir_err = ef
        .iter()
        .find(|f| f.severity == RuleSeverity::Error)
        .expect("expected ENOTDIR Error finding");
    assert_eq!(enotdir_err.rule_id, RULE_ID);
    assert!(enotdir_err.message.contains("unreadable directory"));

    // Dangling symlink at `root/src` must also fail closed (kills symlink_metadata -> exists).
    #[cfg(unix)]
    {
        let sym_ws = tempfile::tempdir().unwrap();
        let sc = sym_ws.path().join("contracts");
        std::fs::create_dir_all(&sc).unwrap();
        std::os::unix::fs::symlink(
            sym_ws.path().join("missing_target"),
            sym_ws.path().join("src"),
        )
        .unwrap();
        let (sg, sf) = run_misleading_contract_dir_gate(&sc);
        assert!(!sg.passed, "dangling src symlink must fail closed");
        assert_eq!(sf.len(), 1, "expected dangling-symlink finding: {sf:?}");
        assert_eq!(sf[0].severity, RuleSeverity::Error);
        assert!(sf[0].message.contains("unreadable directory"));
    }

    // When `src/` already has `.rs` files, `contracts/*.rs` MUST NOT be over-scanned (kills `if rusts.is_empty()` -> `if true`).
    let scoped_ws = tempfile::tempdir().unwrap();
    let sc2 = scoped_ws.path().join("contracts");
    let ss2 = scoped_ws.path().join("src");
    std::fs::create_dir_all(&sc2).unwrap();
    std::fs::create_dir_all(&ss2).unwrap();
    std::fs::write(ss2.join("clean.rs"), "pub fn ok() -> i32 { 1 }\n").unwrap();
    std::fs::write(
        sc2.join("ignored_bad.rs"),
        "#[ensures(ret > 0)]\npub fn should_not_scan(x: i32) -> i32 { if x < 0 { return -1; } x }\n",
    )
    .unwrap();
    let (sg2, sf2) = run_misleading_contract_dir_gate(&sc2);
    assert!(
        sg2.passed && sf2.is_empty(),
        "contracts/*.rs must not be scanned when src/ has .rs files: {sf2:?}"
    );
    assert_eq!(sg2.verdict, Verdict::Pass);

    // Clean contracts-only repo (no src/ or crates/) must PASS with 0 findings (kills symlink_metadata -> true).
    let clean_only_ws = tempfile::tempdir().unwrap();
    let cc = clean_only_ws.path().join("contracts");
    std::fs::create_dir_all(&cc).unwrap();
    std::fs::write(
        cc.join("ok.yaml"),
        "equations:\n  e1:\n    postconditions:\n      - \"output.len() == input.len()\"\n",
    )
    .unwrap();
    let (cg, cf) = run_misleading_contract_dir_gate(&cc);
    assert!(
        cg.passed && cf.is_empty(),
        "clean contracts-only repo must pass with 0 findings: {cf:?}"
    );

    // Missing contracts dir even when clean src/ok.rs exists MUST fail closed (kills !contract_dir.is_dir() -> false).
    let miss_ws = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(miss_ws.path().join("src")).unwrap();
    std::fs::write(
        miss_ws.path().join("src/ok.rs"),
        "pub fn ok() -> i32 { 1 }\n",
    )
    .unwrap();
    let (mg, mf) = run_misleading_contract_dir_gate(&miss_ws.path().join("contracts"));
    assert!(!mg.passed, "missing contracts dir must fail closed");
    assert_eq!(mg.verdict, Verdict::from_gate(false, false));
    assert!(
        mf.iter().any(|f| f.message.contains("does not exist")),
        "expected 'does not exist' finding, got: {mf:?}"
    );
    // Passing a regular FILE at `root/contracts_file` (sibling of clean `root/src/ok.rs`) must fail closed
    // (kills `!contract_dir.is_dir()` -> `!contract_dir.exists()`).
    let file_contract_dir = miss_ws.path().join("contracts_file");
    std::fs::write(&file_contract_dir, "not a directory").unwrap();
    let (fg, ff) = run_misleading_contract_dir_gate(&file_contract_dir);
    assert!(!fg.passed, "regular file as contract_dir must fail closed");
    assert_eq!(fg.verdict, Verdict::from_gate(false, false));
    match &fg.detail {
        crate::lint::GateDetail::Validate {
            contracts,
            errors,
            warnings,
            error_messages,
        } => {
            assert_eq!((*contracts, *errors, *warnings), (0, 1, 0));
            assert_eq!(error_messages.len(), 1);
            assert!(error_messages[0].contains("does not exist"));
        }
        other => panic!("expected GateDetail::Validate, got: {other:?}"),
    }
    let expected_path = file_contract_dir.display().to_string();
    assert_eq!(
        ff.len(),
        1,
        "expected 1 finding for file contract_dir: {ff:?}"
    );
    assert_eq!(ff[0].severity, RuleSeverity::Error);
    assert_eq!(ff[0].rule_id, RULE_ID);
    assert_eq!(ff[0].file, expected_path);
    assert!(ff[0].message.contains("does not exist"));
    assert!(ff[0].message.contains(&expected_path));

    // .git/ subdirectory inside src/ MUST be skipped (kills dropping ".git" from skip list at :153).
    let git_ws = tempfile::tempdir().unwrap();
    let gc = git_ws.path().join("contracts");
    let gs = git_ws.path().join("src/.git");
    std::fs::create_dir_all(&gc).unwrap();
    std::fs::create_dir_all(&gs).unwrap();
    std::fs::write(
        git_ws.path().join("src/ok.rs"),
        "pub fn ok() -> i32 { 1 }\n",
    )
    .unwrap();
    std::fs::write(
        gs.join("bad.rs"),
        "#[ensures(ret > 0)]\npub fn ignored(x: i32) -> i32 { if x < 0 { return -1; } x }\n",
    )
    .unwrap();
    let (gg, gf) = run_misleading_contract_dir_gate(&gc);
    assert!(gg.passed && gf.is_empty(), ".git must be skipped: {gf:?}");

    // Bare `extern fn` (without "C") + Reference/Array/Slice/Paren param arms in collect_idents (:80, :101-103).
    let bare_ext = concat!(
        "pub struct NonRepr { a: i32 }\n",
        "pub extern fn bad_bare(x: NonRepr) {}\n",
        "pub extern \"C\" fn bad_ref(p: &NonRepr) {}\n",
        "pub extern \"C\" fn bad_arr(p: [NonRepr; 2]) {}\n",
        "pub extern \"C\" fn bad_slice(p: &[NonRepr]) {}\n",
        "pub extern \"C\" fn bad_paren(p: (NonRepr)) {}\n",
    );
    let bf = scan_rust_misleading(bare_ext, "src/ffi.rs");
    assert_eq!(
        bf.len(),
        5,
        "all 5 C-ABI non-repr(C) param forms must be flagged: {bf:?}"
    );
    for name in ["bad_bare", "bad_ref", "bad_arr", "bad_slice", "bad_paren"] {
        assert!(
            bf.iter().any(|f| f.message.contains(name)),
            "missing {name}: {bf:?}"
        );
    }
    // Directly exercise Type::Group arm in collect_idents (:103).
    let grp_ty = syn::Type::Group(syn::TypeGroup {
        group_token: Default::default(),
        elem: Box::new(syn::parse_str::<syn::Type>("NonRepr").unwrap()),
    });
    let mut grp_ids = Vec::new();
    collect_idents(&grp_ty, &mut grp_ids);
    assert_eq!(grp_ids, vec!["NonRepr".to_string()]);

    // #[repr(align(8), C)], #[repr(packed(2), C)], and #[repr(packed, C)] are valid C-ABI structs (must NOT be flagged).
    let align_c = "#[repr(align(8), C)]\npub struct AlignedC { a: i32 }\n#[repr(packed(2), C)]\npub struct PackedC { a: i32 }\n#[repr(packed, C)]\npub struct BarePackedC { a: i32 }\npub extern \"C\" fn ok_aligned(a: AlignedC, b: PackedC, c: BarePackedC) {}\n";
    let af = scan_rust_misleading(align_c, "src/align.rs");
    assert!(
        af.is_empty(),
        "#[repr(align(8), C)] must be accepted: {af:?}"
    );

    // YAML boolean `false` postcondition must NOT be flagged as tautology `true` (pins Value::Bool(true) at :117).
    let bool_false_yaml = "equations:\n  e1:\n    postconditions:\n      - false\n";
    assert!(
        scan_yaml_misleading(bool_false_yaml, "c/bf.yaml").is_empty(),
        "postconditions: [false] must not trigger bool-true tautology"
    );

    // Non-string YAML equation key -> "<unnamed>" (kills :126 unwrap_or->""), sequence equations -> "equations[1]" (pins :127).
    let num_key_yaml = "equations:\n  1:\n    postconditions:\n      - \"true\"\n";
    let nf = scan_yaml_misleading(num_key_yaml, "c/num.yaml");
    assert_eq!(nf.len(), 1, "num key yaml: {nf:?}");
    assert!(
        nf[0].message.contains("<unnamed>"),
        "got: {}",
        nf[0].message
    );

    let seq_eq_yaml = "equations:\n  - postconditions:\n      - \"output.len() == input.len()\"\n  - postconditions:\n      - \"true\"\n";
    let sqf = scan_yaml_misleading(seq_eq_yaml, "c/seq.yaml");
    assert_eq!(sqf.len(), 1, "seq eq yaml: {sqf:?}");
    assert!(
        sqf[0].message.contains("equations[1]"),
        "got: {}",
        sqf[0].message
    );
}
