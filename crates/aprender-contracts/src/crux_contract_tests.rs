//! #8150 CT-1: Verification tests for `contracts/crux-magnitude-measurement-v1.yaml`.

use std::path::PathBuf;

use crate::error::Severity;
use crate::schema::{parse_contract, validate_contract};

const CONTRACT_REL: &str = "contracts/crux-magnitude-measurement-v1.yaml";

fn contract_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(CONTRACT_REL)
}

#[test]
fn crux_ct1_contract_parses_and_validates_cleanly() {
    let path = contract_path();
    let contract =
        parse_contract(&path).unwrap_or_else(|e| panic!("failed to parse {}: {e}", path.display()));
    let violations = validate_contract(&contract);
    let errors: Vec<_> = violations
        .iter()
        .filter(|v| v.severity == Severity::Error)
        .collect();
    assert!(
        errors.is_empty(),
        "CRUX contract validation errors: {errors:?}"
    );
    assert_eq!(contract.metadata.version, "1.0.0");
    assert!(contract
        .metadata
        .references
        .iter()
        .any(|r| r == "aprender#8150"));
}

#[test]
fn crux_ct1_contract_declares_all_required_measurement_invariants() {
    let path = contract_path();
    let raw = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    let contract = parse_contract(&path).expect("parse CRUX contract");

    for eq_name in [
        "measured_competitor_baseline",
        "immutable_commit_pinning",
        "explicit_measurement_state",
        "hardware_tuple_and_quiet_host",
        "positive_finite_metrics_with_units",
    ] {
        assert!(
            contract.equations.contains_key(eq_name),
            "missing required CRUX equation `{eq_name}`"
        );
    }

    for required_token in [
        "synthetic == false",
        "derived == false",
        "[0-9a-f]{40}",
        "MEASURED",
        "NOT_MEASURED",
        "hardware_tuple",
        "throughput_tok_s.is_finite()",
        "latency_ms.is_finite()",
        "tok/s",
    ] {
        assert!(
            raw.contains(required_token),
            "CRUX contract missing required invariant token `{required_token}`"
        );
    }

    assert_eq!(contract.falsification_tests.len(), 5);
    for id in [
        "F-CRUX-001",
        "F-CRUX-002",
        "F-CRUX-003",
        "F-CRUX-004",
        "F-CRUX-005",
    ] {
        assert!(
            contract.falsification_tests.iter().any(|t| t.id == id),
            "missing falsification test `{id}`"
        );
    }
}
