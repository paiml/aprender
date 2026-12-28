//! #7484 G-02: pin the `/v1/responses` response body key set against a vendored fixture.
//! Provenance and verification status live in the fixture's own fields.

use serde_json::Value;
use std::collections::BTreeSet;

use crate::api::openai_responses::build_response_body;

fn fixture(test: &str) -> Option<Value> {
    let raw = crate::lean_cases::workspace_file_or_skip(
        test,
        "tests/fixtures/schemas/openai-responses-keyset.json",
    )?;
    Some(serde_json::from_str(&raw).expect("keyset fixture is JSON"))
}

fn object_keys(v: &Value) -> BTreeSet<String> {
    v.as_object()
        .expect("value is a JSON object")
        .keys()
        .cloned()
        .collect()
}

fn fixture_keys(f: &Value, field: &str) -> BTreeSet<String> {
    f[field]
        .as_array()
        .unwrap_or_else(|| panic!("fixture field {field} is an array"))
        .iter()
        .map(|k| k.as_str().expect("key is a string").to_owned())
        .collect()
}

/// Documented keys minus the keys the text-only builder omits on purpose.
fn emitted_per_fixture(f: &Value, level: &str) -> BTreeSet<String> {
    let documented = fixture_keys(f, &format!("documented_{level}"));
    let not_emitted = fixture_keys(f, &format!("not_emitted_{level}"));
    assert!(
        not_emitted.is_subset(&documented),
        "{level}: every not_emitted key must be documented"
    );
    documented.difference(&not_emitted).cloned().collect()
}

#[test]
fn responses_body_key_set_matches_vendored_fixture() {
    let Some(f) = fixture("responses_body_key_set_matches_vendored_fixture") else {
        return;
    };
    let url = f["source_url"].as_str().expect("source_url is a string");
    assert!(url.starts_with("https://"), "{url}");
    let body = build_response_body("resp_1", "m", "hi", 3, 4);
    assert_eq!(object_keys(&body), emitted_per_fixture(&f, "top"));
    assert_eq!(object_keys(&body["usage"]), emitted_per_fixture(&f, "usage"));
    assert_eq!(
        object_keys(&body["output"][0]),
        emitted_per_fixture(&f, "output_message")
    );
}
