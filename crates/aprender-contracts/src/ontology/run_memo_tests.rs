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
        let again = document(&file).expect("kept");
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
    let about = |file: &Path| {
        let read = |c: &Contract| c.metadata.description.clone();
        each_contract(&[file.to_path_buf()], read).pop().flatten()
    };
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

/// The corpus readers against one file after another, whatever the memo held before and whatever the threads do.
#[test]
fn the_corpus_readers_equal_reading_the_files_in_turn() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let mut files = Vec::new();
    for i in 0..120 {
        let file = tmp.path().join(format!("c{i:03}.yaml"));
        let body: Vec<u8> = match i % 6 {
            0 => format!("metadata: {{version: '{i}', description: d}}\n").into_bytes(),
            1 => format!("metadata: {{version: '{i}'}}\nk: 1\nk: 2\n").into_bytes(),
            2 => b"metadata: {version\n".to_vec(),
            3 => vec![0xff, 0xfe],
            4 => Vec::new(),
            _ => format!("- {i}\n").into_bytes(),
        };
        if i % 30 != 29 {
            std::fs::write(&file, body).expect("write"); // the rest are files that are not there
        }
        files.push(file);
    }
    let direct: Vec<Option<Value>> = files
        .iter()
        .map(|f| serde_yaml::from_str(&std::fs::read_to_string(f).ok()?).ok())
        .collect();
    let version = |c: &Contract| c.metadata.version.clone();
    let versions: Vec<Option<String>> = files
        .iter()
        .map(|f| parse_contract(f).ok().map(|c| version(&c)))
        .collect();
    assert!((20..100).contains(&direct.iter().flatten().count()));
    assert!(versions.iter().flatten().count() >= 20);
    let own = |docs: Vec<Option<Rc<Value>>>| -> Vec<Option<Value>> {
        docs.iter().map(|d| d.as_deref().cloned()).collect()
    };

    for known in [0, 1, 50, 120] {
        let _memo = scope();
        for file in &files[..known] {
            let _ = document(file);
        }
        let loaded: Vec<PathBuf> = files[..known]
            .iter()
            .filter(|f| parse_contract(f).is_ok())
            .cloned()
            .collect();
        let contracts = loaded
            .iter()
            .map(|f| ("s".to_string(), parse_contract(f).expect("parses")));
        share_contracts(loaded.clone(), &Rc::new(contracts.collect()));
        for n in [0, 1, 5, 120] {
            assert_eq!(own(documents(&files[..n])), direct[..n], "{known} known");
            assert_eq!(each_contract(&files[..n], version), versions[..n]);
        }
    }
    assert_eq!(own(documents(&files)), direct, "outside a scope");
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
