//! What the run memo keeps, for how long, and that it answers as a direct read does.

use super::*;
use crate::ontology::extract::code::resolve_all;

fn write(file: &Path, text: &str) {
    std::fs::write(file, text).expect("write");
}

fn holds_nothing() -> bool {
    MEMO.with_borrow(|m| {
        m.scopes == 0
            && m.documents.is_empty()
            && m.contracts.is_empty()
            && m.contract_at.is_empty()
            && m.resolutions.is_empty()
    })
}

#[test]
fn a_document_reads_as_a_direct_parse_and_once_per_scope() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let file = tmp.path().join("a.yaml");
    write(&file, "a: [1, {b: two}]\n");
    let direct: Value = serde_yaml::from_str("a: [1, {b: two}]\n").expect("yaml");

    // No scope: every call reads the disk and nothing is kept.
    assert_eq!(document(&file).as_deref(), Some(&direct));
    write(&file, "a: 2\n");
    let changed: Value = serde_yaml::from_str("a: 2\n").expect("yaml");
    assert_eq!(document(&file).as_deref(), Some(&changed));
    assert!(holds_nothing());

    let outer = scope();
    let first = document(&file).expect("parses");
    {
        let _inner = scope();
        let again = document_of(&file, "ignored: the file was read already").expect("kept");
        assert!(Rc::ptr_eq(&first, &again));
    }
    let after_inner = document(&file).expect("an inner scope frees nothing");
    assert!(Rc::ptr_eq(&first, &after_inner));
    drop(outer);
    assert!(holds_nothing());
}

#[test]
fn a_file_that_does_not_parse_is_none_and_stays_none() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let bad = tmp.path().join("bad.yaml");
    write(&bad, "a: b: c: {{{{\n");
    let _memo = scope();
    assert!(document(&bad).is_none());
    assert!(document(&tmp.path().join("missing.yaml")).is_none());
    write(&bad, "a: 1\n");
    assert!(document(&bad).is_none(), "one run judges one state");
}

#[test]
fn a_contract_is_looked_up_by_path_or_parsed() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let text = |about: &str| format!("metadata:\n  version: \"1.0.0\"\n  description: {about}\n");
    let (loaded, other) = (tmp.path().join("k.yaml"), tmp.path().join("o.yaml"));
    write(&loaded, &text("loaded"));
    write(&other, &text("other"));
    let about = |file: &Path| with_contract(file, |c| c.metadata.description.clone());
    let contracts = Rc::new(vec![(
        "k".to_string(),
        parse_contract(&loaded).expect("parses"),
    )]);

    share_contracts(vec![loaded.clone()], &contracts);
    assert!(holds_nothing(), "nothing is shared outside a scope");

    let memo = scope();
    share_contracts(vec![loaded.clone()], &contracts);
    write(&loaded, &text("changed on disk"));
    assert_eq!(about(&loaded).as_deref(), Some("loaded"));
    assert_eq!(about(&other).as_deref(), Some("other"));
    assert_eq!(about(&tmp.path().join("missing.yaml")), None);
    drop(memo);
    assert_eq!(about(&loaded).as_deref(), Some("changed on disk"));
    assert_eq!(Rc::strong_count(&contracts), 1, "the scope kept no copy");
}

#[test]
fn the_bindings_are_resolved_once_per_scope_with_the_same_answer() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/ont/code-bound")
        .join("contracts");
    let direct = resolve_all(&dir);
    let _memo = scope();
    let mut runs = 0;
    let mut ask = || {
        resolution(&dir, || {
            runs += 1;
            resolve_all(&dir)
        })
    };
    let (first, second) = (ask(), ask());
    assert_eq!(runs, 1);
    assert!(Rc::ptr_eq(&first, &second));
    assert_eq!(first.symbols, direct.symbols);
    assert_eq!(first.stats, direct.stats);
    assert_eq!(first.at_workspace_root, direct.at_workspace_root);
}
