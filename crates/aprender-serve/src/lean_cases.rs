//! Tables of cases that stand in a Lean file. A theorem there proves each row for the model, and a
//! test here asks the program for the same rows.

/// The rows of `def <name>`. A Lean tuple is a JSON array once its brackets are changed, so a table
/// holds numbers, `true` and `false`, texts, lists and tuples, and no round bracket in a text.
pub(crate) fn rows<T: serde::de::DeserializeOwned>(lean: &str, name: &str) -> Vec<T> {
    let table = lean.split(&format!("\ndef {name} :")).nth(1);
    let table = table.and_then(|rest| rest.split(":=\n").nth(1));
    let table = table.and_then(|rest| rest.split("\n\n").next());
    let json = table
        .expect("the table")
        .replace('(', "[")
        .replace(')', "]");
    let rows: Vec<T> = serde_json::from_str(&json).expect("rows of literals");
    assert!(!rows.is_empty(), "{name} has no row");
    rows
}

/// Workspace file contents on the two-sided `#4175` rule: fails in tree when missing, skips by
/// name out of tree (e.g. unpacked published `.crate` tarball).
pub(crate) fn workspace_file_or_skip(test: &str, rel: &str) -> Option<String> {
    provable_contracts::workspace_file_or_skip!(test, rel)
}
