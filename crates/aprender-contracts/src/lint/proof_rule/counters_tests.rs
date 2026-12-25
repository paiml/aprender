use super::*;

const ONE: &str =
    "inner_counters:\n  - { item: \"c::depth\", counter: nesting, why: only the walk reads it, \
                   test: \"crates/c/src/lib.rs::ties_it\", form: aa }\n";

fn read(yaml: &str) -> (Vec<Entry>, Vec<String>) {
    let doc = serde_yaml::from_str(yaml).expect("yaml");
    entries(&[("c".to_string(), "contracts/c.yaml".to_string(), doc)])
}

fn changed(keys: &[&str]) -> BTreeMap<String, String> {
    let pairs = keys.iter().map(|k| ((*k).to_string(), "aa".to_string()));
    pairs.collect()
}

#[test]
fn an_entry_has_all_five_fields_and_no_other() {
    let (good, bad) = read(ONE);
    assert!(bad.is_empty() && good.len() == 1, "{bad:?}");
    let first = &good[0];
    assert_eq!(first.counter.item, "c::depth");
    assert_eq!(first.contract, "contracts/c.yaml");
    for yaml in [
        ONE.replace("form: aa", "form: aa, until: 2030"),
        ONE.replace(", form: aa", ""),
        "inner_counters: yes\n".to_string(),
    ] {
        let (none, bad) = read(&yaml);
        assert!(none.is_empty() && bad.len() == 1, "{yaml}: {bad:?}");
        let want = "contracts/c.yaml: `inner_counters` is not a list";
        assert!(bad[0].contains(want), "{bad:?}");
    }
}

#[test]
fn an_entry_never_covers_a_file() {
    let (none, bad) = read(&ONE.replace("c::depth", "file:assets/t.txt"));
    assert!(none.is_empty() && bad.len() == 1, "{bad:?}");
    let why = &bad[0];
    assert!(
        why.contains("`file:assets/t.txt`") && why.contains("never a file"),
        "{why}"
    );
}

#[test]
fn a_new_entry_for_an_unchanged_item_is_named_and_an_old_one_is_silent() {
    let (now, _) = read(ONE);
    assert!(ahead(&now, &[], &changed(&["c::depth"])).is_empty());
    let planted = ahead(&now, &[], &changed(&["c::price"]));
    assert_eq!(planted.len(), 1, "{planted:?}");
    let why = &planted[0];
    assert!(
        why.contains("`c::depth`") && why.contains("does not change"),
        "{why}"
    );
    assert!(ahead(&now, &now, &changed(&[])).is_empty());
    // Written for another form it is new again.
    let (other, _) = read(&ONE.replace("form: aa", "form: bb"));
    assert_eq!(ahead(&other, &now, &changed(&[])).len(), 1);
}

#[test]
fn an_entry_of_another_form_is_refused_and_its_note_names_it() {
    let (now, _) = read(ONE);
    let root = tempfile::tempdir().expect("tempdir");
    let ask = |form: &str| now[0].refusal(form, root.path(), &mut Crates::default());
    let stale = ask("bb").expect("another form");
    assert!(stale.contains("judged for form aa"), "{stale}");
    // The form matches, so the test is asked, and there is none here.
    let missing = ask("aa").expect("no test");
    assert!(missing.contains("ties_it"), "{missing}");
    let note = now[0].note();
    let parts = [
        "`c::depth`",
        "`nesting`",
        "only the walk reads it",
        "contracts/c.yaml",
    ];
    assert!(parts.iter().all(|p| note.contains(p)), "{note}");
}

#[test]
fn a_form_has_a_short_name_that_follows_the_code() {
    let name = |body: &str| form_name(&[body.to_string()]);
    assert_eq!(name("a").len(), 16);
    assert_eq!(name("a"), name("a"));
    assert_ne!(name("a"), name("b"));
}
