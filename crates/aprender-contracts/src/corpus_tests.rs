use super::*;
use crate::schema::{parse_contract, parse_contract_str};

fn contract_text(name: &str) -> String {
    format!("metadata:\n  version: '1.0.0'\n  description: {name}\nunknown_key: 1\n")
}

fn shown<C: std::fmt::Debug>(r: Result<C, ContractError>) -> String {
    match r {
        Ok(c) => format!("{c:?}"),
        Err(e) => format!("{e:?} {e}"),
    }
}

#[test]
fn equal_texts_are_parsed_once_while_a_share_is_held() {
    let yaml = contract_text("equal texts");
    let _share = share();
    let (a, b) = (text(yaml.clone()), text(yaml.clone()));
    assert!(Arc::ptr_eq(&a, &b));
    assert!(Arc::ptr_eq(&a.value().unwrap(), &b.value().unwrap()));
    assert!(Arc::ptr_eq(&a.contract().unwrap(), &b.contract().unwrap()));
    assert_eq!(a.yaml(), yaml);
}

#[test]
fn a_changed_file_is_read_again_while_a_share_is_held() {
    let _share = share();
    let tmp = tempfile::tempdir().unwrap();
    let file = tmp.path().join("c.yaml");
    for name in ["before the change", "after the change", "before the change"] {
        std::fs::write(&file, contract_text(name)).unwrap();
        let read = read(&file).unwrap();
        assert_eq!(read.contract().unwrap().metadata.description, name);
        assert_eq!(
            read.value().unwrap()["metadata"]["description"].as_str(),
            Some(name)
        );
    }
    std::fs::remove_file(&file).unwrap();
    assert!(read(&file).is_err());
}

#[test]
fn texts_with_the_same_hash_stay_apart() {
    let (one, other) = (contract_text("one"), contract_text("other"));
    let mut kept = Kept {
        shares: 1,
        ..Kept::default()
    };
    let under_other = kept.text(other.clone());
    kept.texts = HashMap::from([(hash_of(&one), vec![under_other])]);
    assert_eq!(kept.text(one.clone()).yaml(), one);
    assert_eq!(kept.text(one.clone()).yaml(), one);
    assert_eq!(kept.texts[&hash_of(&one)].len(), 2);
}

#[test]
fn nothing_is_kept_without_a_share() {
    let yaml = contract_text("without a share");
    let mut kept = Kept::default();
    let first = kept.text(yaml.clone());
    assert!(!Arc::ptr_eq(&first, &kept.text(yaml.clone())));
    assert!(kept.texts.is_empty());

    kept.shares = 2;
    let shared = kept.text(yaml.clone());
    assert!(kept.close().is_empty());
    assert!(
        Arc::ptr_eq(&shared, &kept.text(yaml.clone())),
        "one is still open"
    );
    drop(kept.close());
    assert!(kept.texts.is_empty());
    assert_eq!(kept.shares, 0);
    // A text that somebody still uses outlives the shares.
    assert_eq!(Arc::strong_count(&shared), 1);
    assert_eq!(shared.yaml(), yaml);
}

/// First and later answers, and the first answer after the `Value` was asked for, all equal the plain parses.
#[test]
fn answers_equal_the_plain_parses() {
    let _share = share();
    let mut texts: Vec<String> = [
        "",
        "- 1\n",
        "metadata: {version\n",
        "metadata: {version: '1'}\nk: 1\nk: 2\n",
        "metadata: {version: '1', description: d, version: '2'}\n",
        "metadata: {version: '1', description: d}\nequations:\n  e: {formula: x, formula: y}\n",
        "metadata: {version: '1', description: d}\nequations:\n  e: {formula: x, zz: {a: 1, a: 2}}\n",
        "metadata: {version: '1', description: d}\n1: x\ntrue: y\n",
        "metadata: {version: '1', description: d, kind: simulation}\nequations: {}\n",
    ]
    .map(String::from)
    .to_vec();
    let contracts = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../contracts");
    let mut files = Vec::new();
    crate::lint::collect_yaml_files(&contracts, &mut files);
    assert!(files.len() > 1000);
    texts.extend(
        files
            .iter()
            .step_by(7)
            .filter_map(|f| std::fs::read_to_string(f).ok()),
    );
    let mut refused = 0;
    for yaml in texts {
        let want = shown(parse_contract_str(&yaml));
        let value = serde_yaml::from_str::<Value>(&yaml).ok();
        refused += usize::from(value.is_none());
        let kept = text(yaml.clone());
        assert_eq!(shown(kept.contract()), want, "{yaml}");
        assert_eq!(shown(kept.contract()), want, "asked twice: {yaml}");
        assert_eq!(kept.value().as_deref(), value.as_ref(), "{yaml}");
        assert_eq!(shown(text(yaml.clone()).contract()), want, "{yaml}");
    }
    assert!(refused > 2, "both outcomes must occur");
}

#[test]
fn a_document_asked_for_by_many_threads_is_one_document() {
    let _share = share();
    let yaml = contract_text("many threads");
    let items = vec![(); 200];
    let got = crate::par::map(&items, |()| text(yaml.clone()).contract().unwrap());
    assert!(got.iter().all(|c| Arc::ptr_eq(c, &got[0])));
}

#[test]
fn a_file_and_its_text_parse_alike() {
    let tmp = tempfile::tempdir().unwrap();
    let file = tmp.path().join("c.yaml");
    std::fs::write(&file, contract_text("a file")).unwrap();
    assert_eq!(
        shown(read(&file).unwrap().contract()),
        shown(parse_contract(&file))
    );
}
