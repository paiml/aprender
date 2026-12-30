//! `contracts/ggml-type-v1.yaml`: [`TRAITS`] against the file extracted from upstream ggml, that file
//! against the pin, and the table of the Lean model against the code.

use super::*;
use serde_json::Value;

fn fixture() -> Value {
    serde_json::from_str(include_str!("../fixtures/ggml_traits.json")).expect("fixture is JSON")
}

/// The fixture row of every id, in order of the ids.
fn rows(fixture: &Value) -> &[Value] {
    let rows = fixture["types"].as_array().expect("types");
    assert_eq!(rows.len(), TRAITS.len());
    for (id, row) in rows.iter().enumerate() {
        assert_eq!(row["id"].as_u64(), Some(id as u64));
    }
    rows
}

/// GGMLT-INV-001.
#[test]
fn falsify_ggmlt_001_every_row_is_the_upstream_row() {
    let fixture = fixture();
    for (traits, row) in TRAITS.iter().zip(rows(&fixture)) {
        assert_eq!(row["enum_name"].as_str(), Some(traits.name));
        assert_eq!(row["ggml_name"].as_str(), Some(traits.ggml_name));
        assert_eq!(row["blck_size"].as_u64(), Some(u64::from(traits.blck_size)));
        assert_eq!(row["type_size"].as_u64(), Some(u64::from(traits.type_size)));
        let live = row["status"].as_str().expect("status") == "live";
        assert_eq!(
            traits.family == GgmlFamily::Removed,
            !live,
            "{}",
            traits.name
        );
    }
}

/// GGMLT-INV-002.
#[test]
fn falsify_ggmlt_002_fixture_was_extracted_at_the_pin() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../scripts/llama_pin.toml");
    let pins = std::fs::read_to_string(path).expect("scripts/llama_pin.toml");
    let found: Vec<&str> = pins
        .lines()
        .filter_map(|line| line.strip_prefix("build_commit = \"")?.split('"').next())
        .collect();
    let [pin] = found[..] else {
        panic!("not one build_commit: {found:?}");
    };
    assert!(pin.len() >= 7, "{pin}");
    let fixture = fixture();
    assert_eq!(fixture["pin_build_commit"].as_str(), Some(pin));
    let resolved = fixture["resolved_sha"].as_str().expect("resolved_sha");
    assert_eq!(resolved.len(), 40);
    assert!(resolved.starts_with(pin), "{resolved} is not {pin}");
}

/// GGMLT-INV-005.
#[test]
fn falsify_ggmlt_005_family_agrees_with_is_quantized() {
    let fixture = fixture();
    for (traits, row) in TRAITS.iter().zip(rows(&fixture)) {
        let plain = matches!(
            traits.family,
            GgmlFamily::Float | GgmlFamily::Int | GgmlFamily::Removed
        );
        assert_eq!(
            row["is_quantized"].as_bool(),
            Some(!plain),
            "{}",
            traits.name
        );
    }
}

/// GGMLT-INV-003 and GGMLT-EQ-004, for the code: a removed id is told from an unknown one, and names
/// and sizes are those of the replaced enums. Lean proves the same for its copy of the table, which
/// is compared here row by row.
#[test]
fn falsify_ggmlt_003_ids_names_and_sizes() {
    let removed: Vec<u32> = (0..GGML_TYPE_COUNT)
        .filter(|&id| GgmlType::from_id(id).is_none())
        .collect();
    assert_eq!(removed, REMOVED_IDS);
    for id in REMOVED_IDS {
        let name = TRAITS[id as usize].name;
        let error = GgmlTypeError::Removed { id, name };
        assert_eq!(GgmlType::try_from_id(id), Err(error));
    }
    for id in (43..1000).chain([u32::MAX]) {
        assert_eq!(GgmlType::from_id(id), None);
        assert_eq!(
            GgmlType::try_from_id(id),
            Err(GgmlTypeError::Unknown { id })
        );
    }
    for t in ALL {
        assert_eq!(GgmlType::from_id(t.as_id()), Some(t));
        assert_eq!(GgmlType::from_str_lossy(t.as_str()), Some(t));
        assert_eq!(
            GgmlType::from_str_lossy(&t.as_str().to_ascii_lowercase()),
            Some(t)
        );
    }

    let lean = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../aprender-contracts-staging/lean/ProvableContracts/Theorems/Quantization/GgmlTypeIds.lean"
    );
    let lean = std::fs::read_to_string(lean).expect("the Lean model");
    let table = lean.split("def traits").nth(1).expect("traits");
    let table = table.split(":=").nth(1).expect("its value");
    let table = table.split(']').next().expect("its end");
    let squeeze = |s: &str| s.split_whitespace().collect::<String>();
    let ours: Vec<String> = TRAITS
        .iter()
        .map(|t| format!("(\"{}\",{},{})", t.name, t.blck_size, t.type_size))
        .collect();
    assert_eq!(squeeze(table), format!("[{}", ours.join(",")));
}
