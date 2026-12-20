use super::*;
use crate::lint::rules::find_rule;

#[test]
fn rule_pv_axm_05_is_registered() {
    let rule = find_rule("PV-AXM-05").expect("PV-AXM-05 must be in RULES");
    assert_eq!(rule.default_severity, RuleSeverity::Error);
}

#[test]
fn classifies_caller_vs_library_paths_and_parses_baseline() {
    assert!(is_caller_rs_path("src/main.rs"));
    assert!(is_caller_rs_path("crates/a/src/bin/tool.rs"));
    assert!(is_caller_rs_path("crates/a/tests/integration.rs"));
    assert!(is_caller_rs_path("crates/a/src/foo_tests.rs"));
    assert!(is_caller_rs_path("crates/a/src/foo_test.rs"));
    assert!(!is_caller_rs_path("crates/a/src/lib.rs"));
    assert!(!is_caller_rs_path("crates/a/src/kernels/gemm.rs"));

    let base = parse_baseline_set("# comment\n\ncrates/a/src/lib.rs::legacy_fn\n  \n");
    assert_eq!(base.len(), 1);
    assert!(base.contains("crates/a/src/lib.rs::legacy_fn"));
}

#[test]
fn detects_unlinked_contract_and_respects_callers_and_baseline() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    std::fs::create_dir_all(root.join("crates/demo/src")).unwrap();
    std::fs::create_dir_all(root.join("crates/demo/tests")).unwrap();
    std::fs::create_dir_all(root.join("scripts")).unwrap();
    std::fs::create_dir_all(root.join("contracts")).unwrap();

    std::fs::write(
        root.join("crates/demo/src/lib.rs"),
        r#"
#[contract("demo-v1", equation = "linked")]
pub fn linked_op() -> i32 { 1 }

#[contract("demo-v1", equation = "unlinked")]
pub fn orphan_op() -> i32 { 2 }

#[contract("demo-v1", equation = "baselined")]
pub fn legacy_op() -> i32 { 3 }

struct S;
impl S {
    #[contract("demo-v1", equation = "method")]
    pub fn method_op(&self) -> i32 { 4 }
}
"#,
    )
    .unwrap();
    std::fs::write(
        root.join("crates/demo/tests/smoke.rs"),
        "#[test] fn t() { let _ = linked_op(); let s = S; let _ = s.method_op(); }\n",
    )
    .unwrap();
    std::fs::write(
        root.join("scripts/unlinked_contracts_baseline.txt"),
        "# known legacy\ncrates/demo/src/lib.rs::legacy_op\n",
    )
    .unwrap();

    let (gate, findings) = run_unlinked_contract_dir_gate(root);
    assert!(!gate.passed);
    assert_eq!(findings.len(), 1, "findings: {findings:?}");
    assert!(findings[0]
        .message
        .contains("crates/demo/src/lib.rs::orphan_op"));

    match crate::lint::run_named_gate(&root.join("contracts"), GATE) {
        crate::lint::NamedGateOutcome::Ran { result, findings } => {
            assert_eq!(result.name, GATE);
            assert!(!result.passed);
            assert_eq!(findings.len(), 1);
        }
        _ => panic!("expected NamedGateOutcome::Ran"),
    }
}

#[test]
fn catches_inline_mod_trait_defaults_and_rejects_bare_name_collisions() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    std::fs::create_dir_all(root.join("crates/demo/src")).unwrap();
    std::fs::create_dir_all(root.join("crates/demo/tests")).unwrap();

    std::fs::write(
        root.join("crates/demo/src/lib.rs"),
        r#"
pub mod inner {
    #[contract("demo-v1", equation = "m")]
    pub fn hidden() -> i32 { 1 }
}

pub trait Greeter {
    #[contract("demo-v1", equation = "t")]
    fn default_greet(&self) -> i32 { 2 }
}

pub struct MyParser;
impl MyParser {
    #[contract("demo-v1", equation = "p")]
    pub fn parse() -> i32 { 3 }
}
"#,
    )
    .unwrap();
    // Caller calls OtherParser::parse(), bare parse(), and other::hidden() — NONE of these
    // should falsely satisfy MyParser::parse, inner::hidden, or Greeter::default_greet!
    std::fs::write(
        root.join("crates/demo/tests/smoke.rs"),
        "#[test] fn t() { let _ = OtherParser::parse(); let _ = parse(); let _ = other::hidden(); }\n",
    )
    .unwrap();

    let (gate, findings) = run_unlinked_contract_dir_gate(root);
    assert!(!gate.passed);
    assert_eq!(findings.len(), 3, "findings: {findings:?}");
    assert!(findings
        .iter()
        .any(|f| f.message.contains("crates/demo/src/lib.rs::inner::hidden")));
    assert!(findings.iter().any(|f| f
        .message
        .contains("crates/demo/src/lib.rs::Greeter::default_greet")));
    assert!(findings.iter().any(|f| f
        .message
        .contains("crates/demo/src/lib.rs::MyParser::parse")));
}

#[test]
fn fails_closed_on_missing_root_and_unparseable_rust() {
    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("nope");
    let (g, f) = run_unlinked_contract_dir_gate(&missing);
    assert!(!g.passed);
    assert_eq!(f.len(), 1);

    let broken = dir.path().join("broken.rs");
    std::fs::write(&broken, "fn broken( {").unwrap();
    let (g2, f2) = find_unlinked_contracts(&[("broken.rs".into(), broken)], &[], &BTreeSet::new());
    assert!(!g2.passed);
    assert_eq!(f2.len(), 1);
}

#[test]
fn macro_keyword_before_call_links_and_u32_from_str_does_not_link_free_fn() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    std::fs::create_dir_all(root.join("crates/demo/src/ops")).unwrap();
    std::fs::create_dir_all(root.join("crates/demo/tests")).unwrap();

    std::fs::write(
        root.join("crates/demo/src/lib.rs"),
        r#"
#[contract("demo-v1", equation = "c")]
pub fn check(x: i32) -> i32 { x }

#[contract("demo-v1", equation = "d")]
pub fn demo_fn() -> i32 { 1 }

#[contract("demo-v1", equation = "f")]
pub fn from_str(s: &str) -> usize { s.len() }
"#,
    )
    .unwrap();
    std::fs::write(
        root.join("crates/demo/src/ops/mod.rs"),
        "#[contract(\"demo-v1\", equation = \"o\")]\npub fn ops_fn() -> i32 { 2 }\n",
    )
    .unwrap();
    std::fs::write(
        root.join("crates/demo/tests/smoke.rs"),
        "#[test] fn t() { my_mac!(S { v: check(2) }); let _ = demo::demo_fn(); let _ = ops::ops_fn(); let _ = u32::from_str(\"1\"); }\n",
    )
    .unwrap();

    let (gate, findings) = run_unlinked_contract_dir_gate(root);
    assert!(!gate.passed);
    assert_eq!(findings.len(), 1, "findings: {findings:?}");
    assert!(findings[0]
        .message
        .contains("crates/demo/src/lib.rs::from_str"));
}

#[test]
fn handles_std_mem_take_fn_value_qself_alias_and_macro_turbofish() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    std::fs::create_dir_all(root.join("crates/demo/src")).unwrap();
    std::fs::create_dir_all(root.join("crates/demo/tests")).unwrap();

    std::fs::write(
        root.join("crates/demo/src/lib.rs"),
        r#"
#[contract("demo-v1", equation = "t")]
pub fn take() -> i32 { 0 }

#[contract("demo-v1", equation = "v")]
pub fn val_fn(x: i32) -> i32 { x }

#[contract("demo-v1", equation = "o")]
pub fn orig_fn() -> i32 { 1 }

pub struct Foo;
impl Foo {
    #[contract("demo-v1", equation = "b")]
    pub fn baz() -> i32 { 2 }
    #[contract("demo-v1", equation = "tf")]
    pub fn parse_tf<T>() -> i32 { 3 }
}
"#,
    )
    .unwrap();
    std::fs::write(
        root.join("crates/demo/tests/smoke.rs"),
        r#"
use demo::orig_fn as o;
#[test]
fn t() {
    let mut v = 1;
    let _ = std::mem::take(&mut v);
    let _ = [1].map(val_fn);
    let _ = <Foo as Bar>::baz();
    let _ = o();
    my_mac!(Foo::<i32>::parse_tf());
}
"#,
    )
    .unwrap();

    let (gate, findings) = run_unlinked_contract_dir_gate(root);
    assert!(!gate.passed);
    assert_eq!(findings.len(), 1, "findings: {findings:?}");
    assert!(findings[0].message.contains("crates/demo/src/lib.rs::take"));
}

#[test]
fn rejects_local_shadow_std_in_macro_imported_std_mod_and_macro_method_call() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    std::fs::create_dir_all(root.join("crates/demo/src")).unwrap();
    std::fs::create_dir_all(root.join("crates/demo/tests")).unwrap();

    std::fs::write(
        root.join("crates/demo/src/lib.rs"),
        r#"
#[contract("demo-v1", equation = "c")]
pub fn count() -> i32 { 0 }

#[contract("demo-v1", equation = "t")]
pub fn take() -> i32 { 0 }

#[contract("demo-v1", equation = "m")]
pub fn swap() -> i32 { 0 }

#[contract("demo-v1", equation = "k")]
pub fn check() -> i32 { 0 }
"#,
    )
    .unwrap();
    std::fs::write(
        root.join("crates/demo/tests/smoke.rs"),
        r#"
use std::mem;
#[test]
fn t() {
    let count = 3;
    let _ = count * 2;
    let mut a = 1;
    let mut b = 2;
    my_mac!(std::mem::take(&mut a));
    mem::swap(&mut a, &mut b);
    my_mac!(s.check(2));
}
"#,
    )
    .unwrap();

    let (gate, findings) = run_unlinked_contract_dir_gate(root);
    assert!(!gate.passed);
    assert_eq!(findings.len(), 4, "findings: {findings:?}");
}

#[test]
fn handles_macro_struct_field_std_glob_and_impl_method_local_scoping() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    std::fs::create_dir_all(root.join("crates/demo/src")).unwrap();
    std::fs::create_dir_all(root.join("crates/demo/tests")).unwrap();

    std::fs::write(
        root.join("crates/demo/src/lib.rs"),
        r#"
#[contract("demo-v1", equation = "f1")]
pub fn field_like() -> i32 { 0 }

#[contract("demo-v1", equation = "f2")]
pub fn max() -> i32 { 0 }

#[contract("demo-v1", equation = "f3")]
pub fn scoped_call() -> i32 { 0 }

#[contract("demo-v1", equation = "f4")]
pub fn helper(x: i32) -> i32 { x }

#[contract("demo-v1", equation = "f5")]
pub fn trait_scoped() -> i32 { 0 }
"#,
    )
    .unwrap();
    // F1: Cfg { field_like: 3 }.field_like must NOT link field_like()
    // F3: let scoped_call = 1 in impl method `a` / trait method `a` must NOT hide real calls in `b`
    std::fs::write(
        root.join("crates/demo/tests/f1_f3.rs"),
        r#"
struct H;
impl H {
    fn a() { let scoped_call = 1; let _ = scoped_call; }
    fn b() { let _ = scoped_call(); }
}
trait Tr {
    fn a(&self) { let trait_scoped = 1; let _ = trait_scoped; }
    fn b(&self) { let _ = trait_scoped(); }
}
#[test]
fn t() {
    assert_eq!(Cfg { field_like: 3 }.field_like, 3);
}
"#,
    )
    .unwrap();
    // F2: use std::cmp::*; max(1, 2) must NOT link lib max(),
    //     while explicit `use demo::helper; helper(1)` alongside `use std::io::prelude::*;` MUST link!
    std::fs::write(
        root.join("crates/demo/tests/f2.rs"),
        "use std::cmp::*;\nuse std::io::prelude::*;\nuse demo::helper;\n#[test] fn t() { let _ = max(1, 2); let _ = helper(1); }\n",
    )
    .unwrap();

    let (gate, findings) = run_unlinked_contract_dir_gate(root);
    assert!(!gate.passed);
    assert_eq!(findings.len(), 2, "findings: {findings:?}");
    assert!(findings.iter().any(|f| f.message.contains("field_like")));
    assert!(findings.iter().any(|f| f.message.contains("max")));
    assert!(!findings.iter().any(|f| f.message.contains("scoped_call")));
    assert!(!findings.iter().any(|f| f.message.contains("helper")));
    assert!(!findings.iter().any(|f| f.message.contains("trait_scoped")));
}

#[test]
fn scopes_imports_per_mod_and_covers_aliased_with_std_glob_and_non_std_glob() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    std::fs::create_dir_all(root.join("crates/demo/src")).unwrap();
    std::fs::create_dir_all(root.join("crates/demo/tests")).unwrap();

    std::fs::write(
        root.join("crates/demo/src/lib.rs"),
        r#"
#[contract("demo-v1", equation = "m")]
pub fn max() -> i32 { 0 }

#[contract("demo-v1", equation = "a")]
pub fn aliased_fn() -> i32 { 1 }

#[contract("demo-v1", equation = "g")]
pub fn glob_linked() -> i32 { 2 }
"#,
    )
    .unwrap();
    // (1) mod a imports demo::max, outer fn t() calls max(1, 2) under std::cmp::* -> must NOT link max()
    // (2) std glob + aliased import `use demo::aliased_fn as af; af()` -> MUST link aliased_fn()
    std::fs::write(
        root.join("crates/demo/tests/scoped.rs"),
        r#"
use std::cmp::*;
use demo::aliased_fn as af;
mod a {
    use demo::max;
}
#[test]
fn t() {
    let _ = max(1, 2);
    let _ = af();
}
"#,
    )
    .unwrap();
    // (3) non-std glob `use demo::*; glob_linked()` -> MUST link glob_linked()
    std::fs::write(
        root.join("crates/demo/tests/non_std_glob.rs"),
        "use demo::*;\n#[test] fn t() { let _ = glob_linked(); }\n",
    )
    .unwrap();

    let (gate, findings) = run_unlinked_contract_dir_gate(root);
    assert!(!gate.passed);
    assert_eq!(findings.len(), 1, "findings: {findings:?}");
    assert!(findings[0].message.contains("crates/demo/src/lib.rs::max"));
}

#[test]
fn clears_outer_imports_on_mod_entry_and_restores_all_use_state_after_mod_and_fn() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    std::fs::create_dir_all(root.join("crates/demo/src")).unwrap();
    std::fs::create_dir_all(root.join("crates/demo/tests")).unwrap();

    std::fs::write(
        root.join("crates/demo/src/lib.rs"),
        r#"
#[contract("demo-v1", equation = "e1")]
pub fn leak_in_mod() -> i32 { 0 }

#[contract("demo-v1", equation = "e2")]
pub fn mod_local_ok() -> i32 { 0 }

#[contract("demo-v1", equation = "e3")]
pub fn fn_sibling_ok() -> i32 { 0 }

#[contract("demo-v1", equation = "e4")]
pub fn mod_restore_glob() -> i32 { 0 }

#[contract("demo-v1", equation = "e5")]
pub fn mod_restore_std() -> i32 { 0 }

#[contract("demo-v1", equation = "e6")]
pub fn mod_alias_target() -> i32 { 0 }
"#,
    )
    .unwrap();

    // (1) Outer `use demo::leak_in_mod;` must be cleared on entry to `mod a { use std::cmp::*; ... }`
    // (2) Outer `use std::cmp::mod_local_ok;` must be cleared on entry to `mod b { use demo::mod_local_ok; ... }`
    // (3) Fn-local `use std::cmp::*;` in `fn a()` must not leak to sibling `fn b()`
    // (4) Mod-local `use std::cmp::*;`, `use std::cmp::mod_restore_std;`, and `use demo::mod_alias_target as ghost;`
    //     must all be restored on mod exit (killing dropping std_glob / std_mods / aliases from restore tuple).
    std::fs::write(
        root.join("crates/demo/tests/isolation.rs"),
        r#"
use demo::leak_in_mod;
mod a {
    use std::cmp::*;
    #[test]
    fn t() { let _ = leak_in_mod(1, 2); }
}

use std::cmp::mod_local_ok;
mod b {
    use demo::mod_local_ok;
    #[test]
    fn t() { let _ = mod_local_ok(); }
}

fn fn_with_std_glob() {
    use std::cmp::*;
    let _ = fn_sibling_ok(1, 2);
}
#[test]
fn sibling_after_fn_glob() {
    let _ = fn_sibling_ok();
}

mod c {
    use std::cmp::*;
    use std::cmp::mod_restore_std;
    use demo::mod_alias_target as ghost;
}
#[test]
fn after_mod_c() {
    let _ = mod_restore_glob();
    let _ = mod_restore_std();
    let _ = ghost();
}
"#,
    )
    .unwrap();

    let (gate, findings) = run_unlinked_contract_dir_gate(root);
    assert!(!gate.passed);
    let msgs: Vec<&str> = findings.iter().map(|f| f.message.as_str()).collect();
    assert_eq!(
        findings.len(),
        2,
        "expected only leak_in_mod & mod_alias_target unlinked, got: {msgs:?}"
    );
    assert!(msgs.iter().any(|m| m.contains("leak_in_mod")));
    assert!(msgs.iter().any(|m| m.contains("mod_alias_target")));
    assert!(!msgs.iter().any(|m| m.contains("mod_local_ok")));
    assert!(!msgs.iter().any(|m| m.contains("fn_sibling_ok")));
    assert!(!msgs.iter().any(|m| m.contains("mod_restore_glob")));
    assert!(!msgs.iter().any(|m| m.contains("mod_restore_std")));
}

#[test]
fn handles_use_super_glob_plain_block_use_and_mod_entry_glob_clear() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    std::fs::create_dir_all(root.join("crates/demo/src")).unwrap();
    std::fs::create_dir_all(root.join("crates/demo/tests")).unwrap();

    std::fs::write(
        root.join("crates/demo/src/lib.rs"),
        r#"
#[contract("demo-v1", equation = "s1")]
pub fn super_std_item() -> i32 { 0 }

#[contract("demo-v1", equation = "s2")]
pub fn super_std_glob() -> i32 { 0 }

#[contract("demo-v1", equation = "s3")]
pub fn block_leak() -> i32 { 0 }

#[contract("demo-v1", equation = "s4")]
pub fn mod_clears_glob() -> i32 { 0 }

#[contract("demo-v1", equation = "s5")]
pub fn blk_ali_target() -> i32 { 0 }

#[contract("demo-v1", equation = "s6")]
pub fn blk_std_after() -> i32 { 0 }
"#,
    )
    .unwrap();

    // (1) `use std::cmp::super_std_item;` + `mod t1 { use super::*; ... }` -> must NOT link!
    // (2) `use std::cmp::*;` + `mod t2 { use super::*; ... }` -> must NOT link!
    // (3) Plain block `{ use demo::block_leak; }` must NOT leak past block exit!
    // (4) Outer `use std::cmp::*;` cleared on entry to `mod t4` (no `use super::*`) -> `mod_clears_glob()` MUST link!
    // (5) Plain block `{ use demo::blk_ali_target as ba; use std::cmp::blk_std_after; }` restores both ali & std_m!
    std::fs::write(
        root.join("crates/demo/tests/blocks_and_super.rs"),
        r#"
use std::cmp::super_std_item;
mod t1 {
    use super::*;
    #[test]
    fn a() { let _ = super_std_item(1, 2); }
}

use std::cmp::*;
mod t2 {
    use super::*;
    #[test]
    fn b() { let _ = super_std_glob(1, 2); }
}

mod t4 {
    #[test]
    fn d() { let _ = mod_clears_glob(); }
}

#[test]
fn plain_blocks() {
    {
        use demo::block_leak;
        use demo::blk_ali_target as ba;
        use std::cmp::blk_std_after;
    }
    use std::cmp::*;
    let _ = block_leak(1, 2);
    let _ = ba();
}

mod t5 {
    #[test]
    fn after_block_std_restore() {
        {
            use std::cmp::blk_std_after;
        }
        let _ = blk_std_after();
    }
}
"#,
    )
    .unwrap();

    let (gate, findings) = run_unlinked_contract_dir_gate(root);
    assert!(!gate.passed);
    let msgs: Vec<&str> = findings.iter().map(|f| f.message.as_str()).collect();
    assert_eq!(
        findings.len(),
        4,
        "expected super_std_item, super_std_glob, block_leak, blk_ali_target unlinked; got: {msgs:?}"
    );
    assert!(msgs.iter().any(|m| m.contains("super_std_item")));
    assert!(msgs.iter().any(|m| m.contains("super_std_glob")));
    assert!(msgs.iter().any(|m| m.contains("block_leak")));
    assert!(msgs.iter().any(|m| m.contains("blk_ali_target")));
    assert!(!msgs.iter().any(|m| m.contains("mod_clears_glob")));
    assert!(!msgs.iter().any(|m| m.contains("blk_std_after")));
}

#[test]
fn handles_trailing_use_crate_and_super_super_globs_and_block_local_restore() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    std::fs::create_dir_all(root.join("crates/demo/src")).unwrap();
    std::fs::create_dir_all(root.join("crates/demo/tests")).unwrap();

    std::fs::write(
        root.join("crates/demo/src/lib.rs"),
        r#"
#[contract("demo-v1", equation = "u1")]
pub fn trailing_use_std() -> i32 { 0 }

#[contract("demo-v1", equation = "u2")]
pub fn crate_glob_std() -> i32 { 0 }

#[contract("demo-v1", equation = "u3")]
pub fn super_super_std() -> i32 { 0 }

#[contract("demo-v1", equation = "u4")]
pub fn block_let_ok() -> i32 { 0 }
"#,
    )
    .unwrap();

    // F-1: `use std::cmp::trailing_use_std;` declared AFTER `fn t()` must still apply to `fn t()`
    // F-2: `use crate::*;` and `use super::super::*;` must inherit root/grandparent std imports
    // F-3: `{ let block_let_ok = 1; }` must restore `locals` so subsequent `block_let_ok()` links!
    std::fs::write(
        root.join("crates/demo/tests/f1_f2_f3.rs"),
        r#"
#[test]
fn uses_before_decl() {
    let _ = trailing_use_std(1, 2);
}
use std::cmp::trailing_use_std;
use std::cmp::crate_glob_std;
use std::cmp::super_super_std;

mod m_crate {
    use crate::*;
    #[test]
    fn t() { let _ = crate_glob_std(1, 2); }
}

mod outer {
    mod inner {
        use super::super::*;
        #[test]
        fn t() { let _ = super_super_std(1, 2); }
    }
}

#[test]
fn block_local_restored() {
    {
        let block_let_ok = 1;
        let _ = block_let_ok;
    }
    let _ = block_let_ok();
}
"#,
    )
    .unwrap();

    let (gate, findings) = run_unlinked_contract_dir_gate(root);
    assert!(!gate.passed);
    let msgs: Vec<&str> = findings.iter().map(|f| f.message.as_str()).collect();
    assert_eq!(
        findings.len(),
        3,
        "expected trailing_use_std, crate_glob_std, super_super_std unlinked and block_let_ok linked; got: {msgs:?}"
    );
    assert!(msgs.iter().any(|m| m.contains("trailing_use_std")));
    assert!(msgs.iter().any(|m| m.contains("crate_glob_std")));
    assert!(msgs.iter().any(|m| m.contains("super_super_std")));
    assert!(!msgs.iter().any(|m| m.contains("block_let_ok")));
}

#[test]
fn handles_trailing_use_in_mod_and_block_plus_grouped_super_glob() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    std::fs::create_dir_all(root.join("crates/demo/src")).unwrap();
    std::fs::create_dir_all(root.join("crates/demo/tests")).unwrap();

    std::fs::write(
        root.join("crates/demo/src/lib.rs"),
        r#"
#[contract("demo-v1", equation = "m1")]
pub fn mod_trailing_std() -> i32 { 0 }

#[contract("demo-v1", equation = "m2")]
pub fn blk_trailing_std() -> i32 { 0 }

#[contract("demo-v1", equation = "m3")]
pub fn grouped_glob_std() -> i32 { 0 }

#[contract("demo-v1", equation = "m4")]
pub fn grouped_crate_std() -> i32 { 0 }

#[contract("demo-v1", equation = "m5")]
pub fn depth2_crate_std() -> i32 { 0 }

#[contract("demo-v1", equation = "m6")]
pub fn mixed_glob_std() -> i32 { 0 }

#[contract("demo-v1", equation = "m7")]
pub fn nonglob_crate_ok() -> i32 { 0 }

#[contract("demo-v1", equation = "m8")]
pub fn grouped_std_item() -> i32 { 0 }
"#,
    )
    .unwrap();

    // S-1..S-7: trailing use in mod/block, grouped super/crate globs, depth-2 crate glob,
    // S-5: `use crate::{other, *}` (kills any->all in has_glob Group arm)
    // S-6: non-glob `use crate::other;` must NOT inherit root std scope (kills dropping `&& has_glob`)
    // S-7: non-glob grouped std import `use std::{cmp::grouped_std_item, fmt};` (kills deleting Group arm)
    std::fs::write(
        root.join("crates/demo/tests/s1_s2_f4.rs"),
        r#"
use std::cmp::grouped_glob_std;
use std::cmp::grouped_crate_std;
use std::cmp::depth2_crate_std;
use std::cmp::mixed_glob_std;
use std::cmp::nonglob_crate_ok;
use std::{cmp::grouped_std_item, fmt};

mod m_grouped {
    use super::{*};
    #[test]
    fn t() { let _ = grouped_glob_std(1, 2); }
}

mod m_grouped_crate {
    use crate::{*};
    #[test]
    fn t() { let _ = grouped_crate_std(1, 2); }
}

mod depth1 {
    mod depth2 {
        use crate::*;
        #[test]
        fn t() { let _ = depth2_crate_std(1, 2); }
    }
}

mod m_mixed_glob {
    use crate::{other_item, *};
    #[test]
    fn t() { let _ = mixed_glob_std(1, 2); }
}

mod m_nonglob_crate {
    use crate::other_item;
    #[test]
    fn t() { let _ = nonglob_crate_ok(); }
}

mod m_trailing {
    #[test]
    fn t() { let _ = mod_trailing_std(1, 2); }
    use std::cmp::mod_trailing_std;
}

#[test]
fn blk_trailing() {
    let _ = grouped_std_item(1, 2);
    {
        let _ = blk_trailing_std(1, 2);
        use std::cmp::blk_trailing_std;
    }
}
"#,
    )
    .unwrap();

    let (gate, findings) = run_unlinked_contract_dir_gate(root);
    assert!(!gate.passed);
    let msgs: Vec<&str> = findings.iter().map(|f| f.message.as_str()).collect();
    assert_eq!(
        findings.len(),
        7,
        "all 7 std-imported fns must be unlinked and nonglob_crate_ok must be linked; got: {msgs:?}"
    );
    assert!(msgs.iter().any(|m| m.contains("mod_trailing_std")));
    assert!(msgs.iter().any(|m| m.contains("blk_trailing_std")));
    assert!(msgs.iter().any(|m| m.contains("grouped_glob_std")));
    assert!(msgs.iter().any(|m| m.contains("grouped_crate_std")));
    assert!(msgs.iter().any(|m| m.contains("depth2_crate_std")));
    assert!(msgs.iter().any(|m| m.contains("mixed_glob_std")));
    assert!(msgs.iter().any(|m| m.contains("grouped_std_item")));
    assert!(!msgs.iter().any(|m| m.contains("nonglob_crate_ok")));
}

#[test]
fn skips_bodyless_trait_fn_enforces_has_self_and_resolves_self_qualified_call() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    std::fs::create_dir_all(root.join("crates/demo/src")).unwrap();
    std::fs::create_dir_all(root.join("crates/demo/tests")).unwrap();

    std::fs::write(
        root.join("crates/demo/src/lib.rs"),
        r#"
pub trait ContractTrait {
    #[contract("demo-v1", equation = "bodyless")]
    fn bodyless(&self);
}

pub struct Foo;
impl Foo {
    #[contract("demo-v1", equation = "assoc_no_self")]
    pub fn make() -> i32 { 0 }
}

pub struct Bar;
impl Bar {
    #[contract("demo-v1", equation = "self_assoc")]
    pub fn init() -> i32 { 1 }
}

#[contract("demo-v1", equation = "path_root")]
pub fn encode() -> i32 { 2 }

#[contract("demo-v1", equation = "free_turbofish")]
pub fn encode_gen<T>() -> i32 { 3 }

pub mod inner {
    #[contract("demo-v1", equation = "mod_imported")]
    pub fn hidden() -> i32 { 4 }
}
"#,
    )
    .unwrap();
    // (1) `bodyless` has no default body -> must NOT be flagged (kills dropping n.default.is_some())
    // (2) `other.make()` is a method call, NOT `Foo::make()` -> `Foo::make` MUST stay unlinked (kills dropping cf.has_self &&)
    // (3) `Self::init()` inside `impl Bar` -> MUST link `Bar::init` (kills removing "Self" -> impl_ty)
    // (4) `assert_eq!(encode::run(), 1)` -> `encode` is a path prefix, NOT a bare call, so `encode` MUST stay unlinked!
    // (5) `assert_eq!(encode_gen::<u8>(), 3)` -> free-fn turbofish in macro tokens MUST link `encode_gen`!
    // (6) `use demo::inner::hidden; hidden()` -> imported module fn MUST link `inner::hidden`!
    std::fs::write(
        root.join("crates/demo/tests/reg_three.rs"),
        r#"
use demo::inner::hidden;
impl Bar {
    fn helper() { let _ = Self::init(); }
}
#[test]
fn t() {
    let _ = other.make();
    let _ = make();
    assert_eq!(encode::run(), 1);
    let _ = Foo::encode();
    my_mac!(encode: Vec<u8>);
    assert_eq!(encode_gen::<u8>(), 3);
    let _ = hidden();
}
"#,
    )
    .unwrap();

    let (gate, findings) = run_unlinked_contract_dir_gate(root);
    assert!(!gate.passed);
    let msgs: Vec<&str> = findings.iter().map(|f| f.message.as_str()).collect();
    assert_eq!(
        findings.len(),
        2,
        "only Foo::make and encode should be unlinked: {msgs:?}"
    );
    assert!(msgs.iter().any(|m| m.contains("Foo::make")));
    assert!(msgs.iter().any(|m| m.contains("encode")));

    // F2: `use demo::other::hidden; hidden();` MUST NOT link `inner::hidden` (wrong module)!
    std::fs::write(
        root.join("crates/demo/tests/reg_three.rs"),
        r#"
use demo::other::hidden;
#[test]
fn t_wrong_module_import() {
    let _ = hidden();
}
"#,
    )
    .unwrap();
    let (g_other, f_other) = run_unlinked_contract_dir_gate(root);
    assert!(!g_other.passed);
    assert!(
        f_other.iter().any(|f| f.message.contains("inner::hidden")),
        "use demo::other::hidden must NOT link inner::hidden: {f_other:?}"
    );

    // F1: `use demo::inner::*; hidden();` MUST link `inner::hidden`!
    std::fs::write(
        root.join("crates/demo/tests/reg_three.rs"),
        r#"
use demo::inner::*;
#[test]
fn t_glob_module_import() {
    let _ = hidden();
}
"#,
    )
    .unwrap();
    let (_g_glob, f_glob) = run_unlinked_contract_dir_gate(root);
    assert!(
        !f_glob.iter().any(|f| f.message.contains("inner::hidden")),
        "use demo::inner::*; hidden() MUST link inner::hidden: {f_glob:?}"
    );

    // Explicit same-name import from another module shadows glob import (`use demo::inner::*; use demo::other::hidden; hidden()`).
    std::fs::write(
        root.join("crates/demo/tests/reg_three.rs"),
        r#"
use demo::inner::*;
use demo::other::hidden;
#[test]
fn t_explicit_shadows_glob() {
    let _ = hidden();
}
"#,
    )
    .unwrap();
    let (g_shad, f_shad) = run_unlinked_contract_dir_gate(root);
    assert!(!g_shad.passed);
    assert!(
        f_shad.iter().any(|f| f.message.contains("inner::hidden")),
        "explicit use demo::other::hidden must shadow demo::inner::* glob: {f_shad:?}"
    );

    // F3: documented syntactic receiver-name linking for `has_self` methods (without full type inference):
    // any receiver `.method()` links a `has_self` contract method, while NOT linking non-`has_self` `Foo::make`.
    let m_ws = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(m_ws.path().join("crates/m/src")).unwrap();
    std::fs::create_dir_all(m_ws.path().join("crates/m/tests")).unwrap();
    std::fs::write(
        m_ws.path().join("crates/m/src/lib.rs"),
        "pub struct A;\nimpl A {\n    #[contract(\"m\", equation = \"e\")]\n    pub fn ping(&self) -> i32 { 1 }\n    #[contract(\"m\", equation = \"e\")]\n    pub fn static_fn() -> i32 { 2 }\n}\n",
    )
    .unwrap();
    std::fs::write(
        m_ws.path().join("crates/m/tests/t.rs"),
        "#[test]\nfn t(a: A) { let _ = a.ping(); let _ = a.static_fn(); }\n",
    )
    .unwrap();
    let (gm, fm) = run_unlinked_contract_dir_gate(m_ws.path());
    assert!(!gm.passed);
    assert_eq!(fm.len(), 1, "only static_fn should be unlinked: {fm:?}");
    assert!(fm[0].message.contains("A::static_fn"));
    assert!(!fm.iter().any(|f| f.message.contains("A::ping")));

    // Removing `use demo::inner::hidden;` MUST leave `inner::hidden` unlinked even when bare `hidden()` is called!
    std::fs::write(
        root.join("crates/demo/tests/reg_three.rs"),
        r#"
#[test]
fn t_unimported() {
    let _ = hidden();
}
"#,
    )
    .unwrap();
    let (g_unimp, f_unimp) = run_unlinked_contract_dir_gate(root);
    assert!(!g_unimp.passed);
    assert!(
        f_unimp.iter().any(|f| f.message.contains("inner::hidden")),
        "unimported bare hidden() must NOT link inner::hidden: {f_unimp:?}"
    );
    assert!(!msgs.iter().any(|m| m.contains("encode_gen")));
    assert!(!msgs.iter().any(|m| m.contains("hidden")));
    assert!(!msgs.iter().any(|m| m.contains("bodyless")));
    assert!(!msgs.iter().any(|m| m.contains("Bar::init")));

    // Pin all is_caller_rs_path operands (main.rs, tests/, bin/, _tests.rs, _test.rs, backslash norm).
    for caller in [
        "main.rs",
        "src/main.rs",
        "tests/a.rs",
        "crates/x/tests/a.rs",
        "bin/a.rs",
        "crates/x/bin/a.rs",
        "src/foo_tests.rs",
        "src/foo_test.rs",
        r"tests\win.rs",
        r"crates\x\bin\cli.rs",
    ] {
        assert!(is_caller_rs_path(caller), "{caller} must be caller path");
    }
    for lib_path in [
        "src/lib.rs",
        "src/main_helper.rs",
        "src/binary.rs",
        "src/mytests/a.rs",
    ] {
        assert!(
            !is_caller_rs_path(lib_path),
            "{lib_path} must NOT be caller path"
        );
    }

    // Aggregate CallerRefs::extend must merge sc.std_m so `use std::cmp; demo::cmp::min()` does NOT link top-level `min()`.
    let dir2 = tempfile::tempdir().unwrap();
    let r2 = dir2.path();
    std::fs::create_dir_all(r2.join("crates/demo/src")).unwrap();
    std::fs::create_dir_all(r2.join("crates/demo/tests")).unwrap();
    std::fs::write(
        r2.join("crates/demo/src/lib.rs"),
        "#[contract(\"demo-v1\", equation = \"m\")]\npub fn min() -> i32 { 0 }\n",
    )
    .unwrap();
    std::fs::write(
        r2.join("crates/demo/tests/std_mod_agg.rs"),
        "use std::cmp;\n#[test]\nfn t() { let _ = demo::cmp::min(); }\n",
    )
    .unwrap();
    let (g2, f2) = run_unlinked_contract_dir_gate(r2);
    assert!(!g2.passed);
    assert_eq!(
        f2.len(),
        1,
        "std::cmp prefix must not link top-level min(): {f2:?}"
    );
    assert!(f2[0].message.contains("min"));
}

#[test]
fn qualified_call_to_other_module_does_not_link_free_fn() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(dir.path().join("src")).unwrap();
    std::fs::create_dir_all(dir.path().join("tests")).unwrap();
    std::fs::write(
        dir.path().join("src/render.rs"),
        "#[contract(\"r\")] pub fn render() {}\n",
    )
    .unwrap();
    std::fs::write(
        dir.path().join("tests/other.rs"),
        "#[test] fn t() { other::render(); }\n",
    )
    .unwrap();
    let (gate, findings) = run_unlinked_contract_dir_gate(dir.path());
    assert!(
        !gate.passed,
        "other::render() must NOT link src/render.rs::render: {findings:?}"
    );
    assert!(findings
        .iter()
        .any(|f| f.message.contains("src/render.rs::render")));
}

#[test]
fn unrelated_receiver_method_and_crate_super_qualifiers_do_not_link() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(dir.path().join("src")).unwrap();
    std::fs::create_dir_all(dir.path().join("tests")).unwrap();
    std::fs::write(
        dir.path().join("src/render.rs"),
        "pub struct SecretEngine;\nimpl SecretEngine { #[contract(\"r\")] pub fn run(&self) {} }\n#[contract(\"r\")] pub fn render() {}\n",
    )
    .unwrap();
    std::fs::write(
        dir.path().join("tests/other.rs"),
        "#[test] fn t(other: Other) { other.run(); crate::render(); super::render(); }\n",
    )
    .unwrap();
    let (gate, findings) = run_unlinked_contract_dir_gate(dir.path());
    assert!(
        !gate.passed,
        "unrelated receiver & crate::/super:: must NOT link: {findings:?}"
    );
    assert!(
        findings
            .iter()
            .any(|f| f.message.contains("SecretEngine::run")),
        "{findings:?}"
    );
    assert!(
        findings
            .iter()
            .any(|f| f.message.contains("src/render.rs::render")),
        "{findings:?}"
    );
}

#[test]
fn crate_root_lib_rs_does_not_link_other_module_call() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(dir.path().join("src")).unwrap();
    std::fs::create_dir_all(dir.path().join("tests")).unwrap();
    std::fs::write(
        dir.path().join("src/lib.rs"),
        "#[contract(\"r\")] pub fn render() {}\n",
    )
    .unwrap();
    std::fs::write(
        dir.path().join("tests/other.rs"),
        "#[test] fn t() { other::render(); }\n",
    )
    .unwrap();
    let (gate, findings) = run_unlinked_contract_dir_gate(dir.path());
    assert!(
        !gate.passed,
        "other::render() must NOT link src/lib.rs::render: {findings:?}"
    );
}
