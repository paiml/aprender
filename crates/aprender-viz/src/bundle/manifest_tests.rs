//! Tests for the bundle manifest parser (`bundle` feature).

use serde_json::{json, Value};

use crate::bundle::decode::{BundleError, Mismatch};
use crate::bundle::manifest::{Column, Hex, Manifest, Part, PartKind};

const SHA_A: &str = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
const SHA_B: &str = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";

/// A valid one-eager-part manifest as JSON; each test breaks exactly one field.
fn valid() -> Value {
    json!({
        "format": "apr-map-bundle",
        "version": 1,
        "created_by": "test",
        "hex": { "size": 1.0, "projection": "albers" },
        "parts": [
            {
                "name": "cells",
                "kind": "eager",
                "table": "cells",
                "bytes": 3,
                "rows": 1,
                "columns": [{ "name": "id", "type": "Utf8" }],
                "sha256": SHA_A
            },
            {
                "name": "notes",
                "kind": "lazy",
                "table": "notes",
                "bytes": 5,
                "rows": 2,
                "columns": [],
                "sha256": SHA_B
            }
        ]
    })
}

fn parse_json(v: &Value) -> Result<Manifest, BundleError> {
    Manifest::parse(&serde_json::to_vec(v).expect("test JSON serializes"))
}

/// Break `valid()` with `edit`, parse it, and return the error field and reason.
fn refused(edit: impl FnOnce(&mut Value)) -> (String, String) {
    let mut v = valid();
    edit(&mut v);
    match parse_json(&v) {
        Err(BundleError::Manifest { field, reason }) => (field, reason),
        other => panic!("expected a Manifest refusal, got {other:?}"),
    }
}

#[test]
fn valid_manifest_parses_and_round_trips() {
    let manifest = Manifest {
        format: "apr-map-bundle".into(),
        version: 1,
        created_by: "test".into(),
        hex: Hex { size: 2.5, projection: "albers".into() },
        parts: vec![Part {
            name: "cells".into(),
            kind: PartKind::Eager,
            table: "cells".into(),
            bytes: 3,
            rows: 1,
            columns: vec![Column { name: "id".into(), column_type: "Utf8".into() }],
            sha256: SHA_A.into(),
        }],
    };
    let bytes = serde_json::to_vec(&manifest).expect("manifest serializes");
    let parsed = Manifest::parse(&bytes).expect("a valid manifest parses");
    assert_eq!(parsed, manifest, "parse(serialize(m)) == m");
    assert!(parse_json(&valid()).is_ok(), "the fixture itself is valid");
}

#[test]
fn wrong_format_names_the_format_field() {
    let (field, _) = refused(|v| v["format"] = json!("not-a-bundle"));
    assert_eq!(field, "format");
}

#[test]
fn version_other_than_one_names_the_version_field() {
    let (field, _) = refused(|v| v["version"] = json!(2));
    assert_eq!(field, "version");
}

#[test]
fn short_sha256_names_the_part_sha256_field() {
    let (field, _) = refused(|v| v["parts"][0]["sha256"] = json!("abc"));
    assert_eq!(field, "parts[0].sha256");
}

#[test]
fn uppercase_sha256_is_refused_as_not_lowercase_hex() {
    let (field, _) = refused(|v| v["parts"][0]["sha256"] = json!(SHA_A.to_uppercase()));
    assert_eq!(field, "parts[0].sha256");
}

#[test]
fn empty_part_name_names_the_part_name_field() {
    let (field, _) = refused(|v| v["parts"][0]["name"] = json!(""));
    assert_eq!(field, "parts[0].name");
}

#[test]
fn absolute_part_name_names_the_part_name_field() {
    let (field, _) = refused(|v| v["parts"][0]["name"] = json!("/etc/cells"));
    assert_eq!(field, "parts[0].name");
}

#[test]
fn dotdot_part_name_is_refused() {
    let (field, reason) = refused(|v| v["parts"][0]["name"] = json!("../x"));
    assert_eq!(field, "parts[0].name");
    assert!(reason.contains(".."), "the reason names the rule: {reason}");
}

#[test]
fn duplicate_part_name_names_the_second_part() {
    let (field, _) = refused(|v| v["parts"][1]["name"] = json!("cells"));
    assert_eq!(field, "parts[1].name");
}

#[test]
fn unsorted_parts_name_the_parts_field() {
    let (field, _) = refused(|v| {
        let parts = v["parts"].as_array_mut().expect("parts is an array");
        parts.swap(0, 1);
    });
    assert_eq!(field, "parts");
}

#[test]
fn zero_or_negative_hex_size_names_the_hex_size_field() {
    let (field, _) = refused(|v| v["hex"]["size"] = json!(0.0));
    assert_eq!(field, "hex.size");
    let (field, _) = refused(|v| v["hex"]["size"] = json!(-1.0));
    assert_eq!(field, "hex.size");
}

#[test]
fn unknown_field_is_refused_as_bad_json_for_the_schema() {
    let mut v = valid();
    v["surprise"] = json!(true);
    match parse_json(&v) {
        Err(BundleError::Json(msg)) => assert!(msg.contains("surprise"), "names it: {msg}"),
        other => panic!("expected a Json refusal naming the field, got {other:?}"),
    }
}

#[test]
fn two_eager_parts_sharing_a_table_are_refused_naming_table_and_second_part() {
    let (field, reason) = refused(|v| {
        v["parts"][1]["kind"] = json!("eager");
        v["parts"][1]["table"] = json!("cells");
    });
    assert_eq!(field, "parts[1].table");
    assert!(reason.contains("`cells`"), "names the table: {reason}");
    assert!(reason.contains("`notes`"), "names the second part: {reason}");
}

#[test]
fn an_eager_and_a_lazy_part_sharing_a_table_are_refused_naming_table_and_second_part() {
    let (field, reason) = refused(|v| v["parts"][1]["table"] = json!("cells"));
    assert_eq!(field, "parts[1].table");
    assert!(reason.contains("`cells`"), "names the table: {reason}");
    assert!(reason.contains("`notes`"), "names the second part: {reason}");
}

/// Refuse a part name at index 0 and return the field and reason.
fn name_refused(name: &str) -> (String, String) {
    refused(|v| v["parts"][0]["name"] = json!(name))
}

#[test]
fn trailing_slash_in_part_name_is_refused() {
    let (field, reason) = name_refused("cells/");
    assert_eq!(field, "parts[0].name");
    assert!(reason.contains("empty segment"), "names the rule: {reason}");
}

#[test]
fn doubled_slash_in_part_name_is_refused_as_an_empty_segment() {
    let (field, reason) = name_refused("a//b");
    assert_eq!(field, "parts[0].name");
    assert!(reason.contains("empty segment"), "names the rule: {reason}");
}

#[test]
fn dot_segment_in_part_name_is_refused() {
    let (field, _) = name_refused("a/./b");
    assert_eq!(field, "parts[0].name");
    let (field, _) = name_refused("./a");
    assert_eq!(field, "parts[0].name");
    let (field, _) = name_refused(".");
    assert_eq!(field, "parts[0].name");
    let (field, _) = name_refused("..");
    assert_eq!(field, "parts[0].name");
}

#[test]
fn dotdot_segment_in_part_name_is_refused() {
    let (field, _) = name_refused("a/../b");
    assert_eq!(field, "parts[0].name");
}

#[test]
fn backslash_in_part_name_is_refused() {
    let (field, _) = name_refused("a\\b");
    assert_eq!(field, "parts[0].name");
}

#[test]
fn url_significant_characters_in_part_name_are_refused() {
    for name in ["%2e%2e/x", ".%2E/x", "%2e./x", "a?b", "a#b", "a%20b"] {
        let (field, reason) = name_refused(name);
        assert_eq!(field, "parts[0].name", "{name}");
        assert!(reason.contains("URL-significant"), "{name}: {reason}");
    }
}

#[test]
fn colon_in_part_name_is_refused() {
    let (field, _) = name_refused("c:x");
    assert_eq!(field, "parts[0].name");
}

#[test]
fn control_characters_in_part_name_are_refused() {
    let (field, _) = name_refused("a\tb");
    assert_eq!(field, "parts[0].name");
    let (field, _) = name_refused("a\u{7}b");
    assert_eq!(field, "parts[0].name");
}

#[test]
fn dots_inside_a_segment_are_accepted() {
    let mut v = valid();
    v["parts"][0]["name"] = json!("a..b.parquet");
    assert!(parse_json(&v).is_ok(), "a..b.parquet is a valid part name");
}

#[test]
fn every_bundle_error_variant_has_its_message_text() {
    // Covers the Display text of each variant, plus the Mismatch names it embeds.
    let cases: Vec<(BundleError, &str)> = vec![
        (BundleError::Decode("bad footer".into()), "bundle decode failed: bad footer"),
        (
            BundleError::Json("expected value".into()),
            "bundle manifest is not valid: expected value",
        ),
        (
            BundleError::Manifest {
                field: "parts[1].sha256".into(),
                reason: "must be 64 lowercase hex characters".into(),
            },
            "bundle manifest field `parts[1].sha256` refused: must be 64 lowercase hex characters",
        ),
        (
            BundleError::PartMismatch { name: "cells".into(), what: Mismatch::Sha256 },
            "bundle part `cells` failed its sha256 check",
        ),
        (
            BundleError::PartMismatch { name: "cells".into(), what: Mismatch::Length },
            "bundle part `cells` failed its length check",
        ),
        (
            BundleError::MissingPart { name: "cells".into() },
            "bundle part `cells` is not in the source",
        ),
        (BundleError::NoTable { table: "notes".into() }, "bundle has no lazy table `notes`"),
        (
            BundleError::Build { what: "csv key `ZZZ` at row 3 has no matching shape".into() },
            "bundle build refused: csv key `ZZZ` at row 3 has no matching shape",
        ),
    ];
    for (err, text) in cases {
        assert_eq!(err.to_string(), text);
    }
}

#[test]
fn empty_table_names_the_table_field_of_that_part() {
    // A table name is the lookup key for `Bundle::lazy`; an empty one can never be asked for.
    let (field, reason) = refused(|v| v["parts"][1]["table"] = json!(""));
    assert_eq!(field, "parts[1].table");
    assert!(reason.contains("must not be empty"), "names the rule: {reason}");
}
