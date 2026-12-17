//! #8150 CT-1: Verification tests for `contracts/crux-magnitude-measurement-v1.yaml`.

use crate::error::Severity;
use crate::schema::{parse_contract, validate_contract, ContractKind};

const CONTRACT_REL: &str = "contracts/crux-magnitude-measurement-v1.yaml";

#[test]
fn crux_ct1_contract_parses_and_validates_cleanly() {
    let Some(path) = crate::workspace_path_or_skip!(
        "crux_ct1_contract_parses_and_validates_cleanly",
        CONTRACT_REL
    ) else {
        return;
    };
    let contract =
        parse_contract(&path).unwrap_or_else(|e| panic!("failed to parse {}: {e}", path.display()));
    assert_eq!(
        contract.kind(),
        ContractKind::Kernel,
        "CRUX measurement contract must be kind: kernel so equation validation executes"
    );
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
    assert!(contract.proof_obligations.len() >= 3);
    assert!(contract.kani_harnesses.len() >= 2);
    assert!(contract.qa_gate.is_some());
}

#[test]
fn crux_ct1_contract_declares_all_required_measurement_invariants() {
    let Some(path) = crate::workspace_path_or_skip!(
        "crux_ct1_contract_declares_all_required_measurement_invariants",
        CONTRACT_REL
    ) else {
        return;
    };
    let contract = parse_contract(&path).expect("parse CRUX contract");

    let baseline = contract
        .equations
        .get("measured_competitor_baseline")
        .expect("missing equation `measured_competitor_baseline`");
    assert!(
        baseline.formula.contains("trial_count >= 10"),
        "formula must require trial_count >= 10: {}",
        baseline.formula
    );
    assert_eq!(
        baseline.preconditions,
        vec!["trial_count >= 10 && !synthetic && !derived".to_string()],
        "preconditions must match exact trial_count >= 10 && !synthetic && !derived guard"
    );
    assert!(baseline.formula.contains("synthetic == false"));
    assert!(baseline.formula.contains("derived == false"));

    let pin = contract
        .equations
        .get("immutable_commit_pinning")
        .expect("missing equation `immutable_commit_pinning`");
    assert!(pin.formula.contains("len(apr_commit) == 40"));
    assert!(pin.formula.contains("is_lowercase_hex(apr_commit)"));
    assert!(pin.formula.contains("len(baseline_commit) == 40"));
    assert!(pin.formula.contains("is_lowercase_hex(baseline_commit)"));
    assert!(pin.domain.as_deref().unwrap_or("").contains("[0-9a-f]{40}"));

    let state = contract
        .equations
        .get("explicit_measurement_state")
        .expect("missing equation `explicit_measurement_state`");
    assert!(state.formula.contains("MEASURED"));
    assert!(state.formula.contains("NOT_MEASURED"));

    let host = contract
        .equations
        .get("hardware_tuple_and_quiet_host")
        .expect("missing equation `hardware_tuple_and_quiet_host`");
    assert!(host.formula.contains("hardware_tuple"));
    assert!(host.formula.contains("host_quiet == true"));

    let metrics = contract
        .equations
        .get("positive_finite_metrics_with_units")
        .expect("missing equation `positive_finite_metrics_with_units`");
    assert!(metrics.formula.contains("throughput_tok_s.is_finite()"));
    assert!(metrics.formula.contains("latency_ms.is_finite()"));
    assert!(metrics.formula.contains("tok/s"));
    assert!(metrics.formula.contains("output_equivalent == true"));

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

#[test]
fn crux_ct1_validators_enforce_baseline_bounds_and_commit_sha_pin() {
    use crate::crux_kani::{validate_commit_sha, validate_crux_baseline};

    assert!(validate_crux_baseline(10, false, false, 120.5));
    assert!(!validate_crux_baseline(9, false, false, 120.5));
    assert!(!validate_crux_baseline(10, true, false, 120.5));
    assert!(!validate_crux_baseline(10, false, true, 120.5));
    assert!(!validate_crux_baseline(10, false, false, 0.0));
    assert!(!validate_crux_baseline(10, false, false, f64::NAN));

    assert!(validate_commit_sha(
        b"0123456789abcdef0123456789abcdef01234567"
    ));
    assert!(!validate_commit_sha(
        b"0000000000000000000000000000000000000000"
    ));
    assert!(!validate_commit_sha(
        b"0123456789ABCDEF0123456789abcdef01234567"
    ));
    assert!(!validate_commit_sha(b"deadbeef"));
}
