    use super::*;
    use crate::schema::parse_contract_str;

    #[test]
    fn audit_minimal_contract() {
        let yaml = r#"
metadata:
  version: "1.0.0"
  description: "Minimal"
  references: ["Paper"]
equations:
  f:
    formula: "f(x) = x"
falsification_tests: []
"#;
        let contract = parse_contract_str(yaml).unwrap();
        let report = audit_contract(&contract);
        assert_eq!(report.equations, 1);
        assert_eq!(report.falsification_tests, 0);
        // Should warn about no falsification tests
        assert!(report.violations.iter().any(|v| v.rule == "AUDIT-001"));
    }

    #[test]
    fn audit_complete_contract() {
        let yaml = r#"
metadata:
  version: "1.0.0"
  description: "Complete"
  references: ["Paper"]
equations:
  f:
    formula: "f(x) = x"
proof_obligations:
  - type: invariant
    property: "output is finite"
falsification_tests:
  - id: FALSIFY-001
    rule: "finiteness"
    prediction: "output is always finite"
    if_fails: "overflow"
kani_harnesses:
  - id: KANI-001
    obligation: OBL-001
    bound: 16
"#;
        let contract = parse_contract_str(yaml).unwrap();
        let report = audit_contract(&contract);
        assert_eq!(report.equations, 1);
        assert_eq!(report.obligations, 1);
        assert_eq!(report.falsification_tests, 1);
        assert_eq!(report.kani_harnesses, 1);
        // No errors expected
        let errors: Vec<_> = report
            .violations
            .iter()
            .filter(|v| v.severity == Severity::Error)
            .collect();
        assert!(errors.is_empty(), "Expected no errors, got: {errors:?}");
    }

    #[test]
    fn binding_audit_all_implemented() {
        let yaml = r#"
metadata:
  version: "1.0.0"
  description: "Test"
  references: ["Paper"]
equations:
  f:
    formula: "f(x) = x"
proof_obligations:
  - type: invariant
    property: "output finite"
falsification_tests: []
"#;
        let contract = parse_contract_str(yaml).unwrap();
        let binding = crate::binding::parse_binding_str(
            r#"
version: "1.0.0"
target_crate: test
bindings:
  - contract: test.yaml
    equation: f
    module_path: "test::f"
    function: f
    status: implemented
"#,
        )
        .unwrap();

        let report = audit_binding(&[("test.yaml", &contract)], &binding);
        assert_eq!(report.total_equations, 1);
        assert_eq!(report.bound_equations, 1);
        assert_eq!(report.implemented, 1);
        assert!(
            report
                .violations
                .iter()
                .all(|v| v.severity != Severity::Error)
        );
    }

    #[test]
    fn binding_audit_missing_equation() {
        let yaml = r#"
metadata:
  version: "1.0.0"
  description: "Test"
  references: ["Paper"]
equations:
  f:
    formula: "f(x) = x"
  g:
    formula: "g(x) = x^2"
falsification_tests: []
"#;
        let contract = parse_contract_str(yaml).unwrap();
        let binding = crate::binding::parse_binding_str(
            r#"
version: "1.0.0"
target_crate: test
bindings:
  - contract: test.yaml
    equation: f
    module_path: "test::f"
    function: f
    status: implemented
"#,
        )
        .unwrap();

        let report = audit_binding(&[("test.yaml", &contract)], &binding);
        assert_eq!(report.total_equations, 2);
        assert_eq!(report.bound_equations, 1);
        assert!(report.violations.iter().any(|v| v.rule == "BIND-001"));
    }

    #[test]
    fn binding_audit_not_implemented() {
        let yaml = r#"
metadata:
  version: "1.0.0"
  description: "Test"
  references: ["Paper"]
equations:
  f:
    formula: "f(x) = x"
falsification_tests: []
"#;
        let contract = parse_contract_str(yaml).unwrap();
        let binding = crate::binding::parse_binding_str(
            r#"
version: "1.0.0"
target_crate: test
bindings:
  - contract: test.yaml
    equation: f
    status: not_implemented
"#,
        )
        .unwrap();

        let report = audit_binding(&[("test.yaml", &contract)], &binding);
        assert_eq!(report.not_implemented, 1);
        assert!(report.violations.iter().any(|v| v.rule == "BIND-003"));
    }

    #[test]
    fn audit_warns_on_no_obligations() {
        let yaml = r#"
metadata:
  version: "1.0.0"
  description: "No obligations"
  references: ["Paper"]
equations:
  f:
    formula: "f(x) = x"
falsification_tests:
  - id: FALSIFY-001
    rule: "test"
    prediction: "works"
    if_fails: "broken"
"#;
        let contract = parse_contract_str(yaml).unwrap();
        let report = audit_contract(&contract);
        assert!(report.violations.iter().any(|v| v.rule == "AUDIT-003"));
    }

    #[test]
    fn audit_empty_harness_obligation() {
        let yaml = r#"
metadata:
  version: "1.0.0"
  description: "Empty harness obl"
  references: ["Paper"]
equations:
  f:
    formula: "f(x) = x"
proof_obligations:
  - type: invariant
    property: "output finite"
kani_harnesses:
  - id: KANI-001
    obligation: ""
falsification_tests:
  - id: FALSIFY-001
    rule: "test"
    prediction: "works"
    if_fails: "broken"
"#;
        let contract = parse_contract_str(yaml).unwrap();
        let report = audit_contract(&contract);
        assert!(report.violations.iter().any(|v| v.rule == "AUDIT-002"));
    }

    #[test]
    fn binding_audit_partial_status() {
        let yaml = r#"
metadata:
  version: "1.0.0"
  description: "Partial"
  references: ["Paper"]
equations:
  f:
    formula: "f(x) = x"
proof_obligations:
  - type: invariant
    property: "output finite"
falsification_tests: []
"#;
        let contract = parse_contract_str(yaml).unwrap();
        let binding = crate::binding::parse_binding_str(
            r#"
version: "1.0.0"
target_crate: test
bindings:
  - contract: test.yaml
    equation: f
    module_path: "test::f"
    function: f
    status: partial
"#,
        )
        .unwrap();

        let report = audit_binding(&[("test.yaml", &contract)], &binding);
        assert_eq!(report.partial, 1);
        assert!(report.violations.iter().any(|v| v.rule == "BIND-002"));
    }

    #[test]
    fn binding_audit_multiple_contracts() {
        let yaml1 = r#"
metadata:
  version: "1.0.0"
  description: "Contract 1"
  references: ["Paper"]
equations:
  f:
    formula: "f(x) = x"
falsification_tests: []
"#;
        let yaml2 = r#"
metadata:
  version: "1.0.0"
  description: "Contract 2"
  references: ["Paper"]
equations:
  g:
    formula: "g(x) = x^2"
falsification_tests: []
"#;
        let c1 = parse_contract_str(yaml1).unwrap();
        let c2 = parse_contract_str(yaml2).unwrap();
        let binding = crate::binding::parse_binding_str(
            r#"
version: "1.0.0"
target_crate: test
bindings:
  - contract: a.yaml
    equation: f
    module_path: "test::f"
    function: f
    status: implemented
"#,
        )
        .unwrap();

        let report = audit_binding(&[("a.yaml", &c1), ("b.yaml", &c2)], &binding);
        assert_eq!(report.total_equations, 2);
        assert_eq!(report.bound_equations, 1);
        // g in b.yaml has no binding
        assert!(report.violations.iter().any(|v| v.rule == "BIND-001"));
    }

    fn parse_test_contract(yaml: &str) -> Contract {
        parse_contract_str(yaml).expect("test contract YAML should parse")
    }

    fn parse_test_binding(yaml: &str) -> BindingRegistry {
        crate::binding::parse_binding_str(yaml).expect("test binding YAML should parse")
    }

    fn count_rule(violations: &[Violation], rule: &str) -> usize {
        violations.iter().filter(|v| v.rule == rule).count()
    }

    #[test]
    fn audit_non_kernel_kinds_skip_kernel_rules() {
        for kind_line in [
            "kind: registry",
            "registry: true",
            "kind: pattern",
            "kind: schema",
        ] {
            let yaml = format!(
                r#"
metadata:
  version: "1.0.0"
  description: "Non-kernel exemption"
  references: ["Paper"]
  {kind_line}
equations:
  f:
    formula: "f(x) = x"
falsification_tests: []
"#
            );
            let contract = parse_test_contract(&yaml);
            let report = audit_contract(&contract);
            assert!(
                report.violations.is_empty(),
                "Expected no violations for {kind_line}, got: {:?}",
                report.violations
            );
        }
    }

    #[test]
    fn audit_non_kernel_still_flags_empty_harness_obligation() {
        let yaml = r#"
metadata:
  version: "1.0.0"
  kind: registry
  description: "Registry with broken harness"
  references: ["Paper"]
kani_harnesses:
  - id: KANI-REG-001
    obligation: ""
"#;
        let contract = parse_test_contract(yaml);
        let report = audit_contract(&contract);
        assert_eq!(report.violations.len(), 1);
        let v = &report.violations[0];
        assert_eq!(v.rule, "AUDIT-002");
        assert_eq!(v.severity, Severity::Error);
        assert_eq!(
            v.location.as_deref(),
            Some("kani_harnesses.KANI-REG-001.obligation")
        );
        assert!(v.message.contains("KANI-REG-001"));
    }

    #[test]
    fn audit_kernel_without_equations_skips_audit_003() {
        let yaml_with_test = r#"
metadata:
  version: "1.0.0"
  description: "Equationless kernel with falsification"
  references: ["Paper"]
falsification_tests:
  - id: FALSIFY-001
    rule: "r"
    prediction: "p"
    if_fails: "f"
"#;
        let report = audit_contract(&parse_test_contract(yaml_with_test));
        assert_eq!(report.equations, 0);
        assert!(report.violations.is_empty());

        let yaml_no_test = r#"
metadata:
  version: "1.0.0"
  description: "Equationless kernel without falsification"
  references: ["Paper"]
falsification_tests: []
"#;
        let report_no_test = audit_contract(&parse_test_contract(yaml_no_test));
        assert_eq!(report_no_test.violations.len(), 1);
        assert_eq!(report_no_test.violations[0].rule, "AUDIT-001");
        assert_eq!(count_rule(&report_no_test.violations, "AUDIT-003"), 0);
    }

    #[test]
    fn audit_contract_multiple_defects_deterministic_counts() {
        let yaml = r#"
metadata:
  version: "1.0.0"
  description: "Multiple audit defects"
  references: ["Paper"]
equations:
  f:
    formula: "f(x) = x"
  g:
    formula: "g(x) = x + 1"
proof_obligations: []
falsification_tests: []
kani_harnesses:
  - id: KANI-BAD-1
    obligation: ""
  - id: KANI-OK
    obligation: "OBL-001"
  - id: KANI-BAD-2
    obligation: ""
"#;
        let contract = parse_test_contract(yaml);
        let r1 = audit_contract(&contract);
        let r2 = audit_contract(&contract);

        assert_eq!(r1.equations, 2);
        assert_eq!(r1.obligations, 0);
        assert_eq!(r1.falsification_tests, 0);
        assert_eq!(r1.kani_harnesses, 3);
        assert_eq!(r1.violations.len(), 4);
        assert_eq!(count_rule(&r1.violations, "AUDIT-001"), 1);
        assert_eq!(count_rule(&r1.violations, "AUDIT-002"), 2);
        assert_eq!(count_rule(&r1.violations, "AUDIT-003"), 1);

        let rules1: Vec<(&str, Severity)> = r1
            .violations
            .iter()
            .map(|v| (v.rule.as_str(), v.severity))
            .collect();
        let rules2: Vec<(&str, Severity)> = r2
            .violations
            .iter()
            .map(|v| (v.rule.as_str(), v.severity))
            .collect();
        assert_eq!(rules1, rules2);
    }

    #[test]
    fn obligations_for_equation_excludes_only_simd() {
        let yaml = r#"
metadata:
  version: "1.0.0"
  description: "AppliesTo filtering"
  references: ["Paper"]
equations:
  f:
    formula: "f(x) = x"
proof_obligations:
  - type: invariant
    property: "default applies_to"
  - type: invariant
    property: "all"
    applies_to: all
  - type: invariant
    property: "scalar"
    applies_to: scalar
  - type: invariant
    property: "simd 1"
    applies_to: simd
  - type: invariant
    property: "converter"
    applies_to: converter
  - type: invariant
    property: "not_applicable"
    applies_to: not_applicable
    na_reason: "measurement"
    na_owner: "bench"
  - type: invariant
    property: "custom algorithm"
    applies_to: degree
  - type: equivalence
    property: "simd 2"
    applies_to: simd
"#;
        let contract = parse_test_contract(yaml);
        assert_eq!(contract.proof_obligations.len(), 8);
        assert_eq!(obligations_for_equation(&contract), 6);

        let simd_only_yaml = r#"
metadata:
  version: "1.0.0"
  description: "SIMD only"
  references: ["Paper"]
proof_obligations:
  - type: equivalence
    property: "simd only"
    applies_to: simd
"#;
        assert_eq!(
            obligations_for_equation(&parse_test_contract(simd_only_yaml)),
            0
        );
    }

    #[test]
    fn binding_audit_pending_status_and_severity() {
        let contract = parse_test_contract(
            r#"
metadata:
  version: "1.0.0"
  description: "Pending status"
  references: ["Paper"]
equations:
  f:
    formula: "f(x) = x"
proof_obligations:
  - type: invariant
    property: "finite"
"#,
        );
        let binding = parse_test_binding(
            r#"
version: "1.0.0"
target_crate: test
bindings:
  - contract: test.yaml
    equation: f
    status: pending
"#,
        );
        let report = audit_binding(&[("test.yaml", &contract)], &binding);
        assert_eq!(report.total_equations, 1);
        assert_eq!(report.bound_equations, 1);
        assert_eq!(report.implemented, 0);
        assert_eq!(report.partial, 0);
        assert_eq!(report.not_implemented, 1);
        assert_eq!(report.total_obligations, 1);
        assert_eq!(report.covered_obligations, 0);
        assert_eq!(report.violations.len(), 1);
        assert_eq!(report.violations[0].rule, "BIND-004");
        assert_eq!(report.violations[0].severity, Severity::Warning);
        assert_eq!(report.violations[0].location.as_deref(), Some("bindings.f"));
        assert!(report.violations[0].message.contains("pending"));
    }

    #[test]
    fn binding_audit_covered_obligations_scales_per_implemented_equation_and_excludes_simd() {
        let contract = parse_test_contract(
            r#"
metadata:
  version: "1.0.0"
  description: "Multi equation obligation coverage"
  references: ["Paper"]
equations:
  f:
    formula: "f(x) = x"
  g:
    formula: "g(x) = x^2"
proof_obligations:
  - type: invariant
    property: "non-simd 1"
    applies_to: scalar
  - type: bound
    property: "non-simd 2"
  - type: equivalence
    property: "simd equivalence"
    applies_to: simd
"#,
        );
        let both_impl = parse_test_binding(
            r#"
version: "1.0.0"
target_crate: test
bindings:
  - contract: test.yaml
    equation: f
    module_path: "test::f"
    function: f
    status: implemented
  - contract: test.yaml
    equation: g
    module_path: "test::g"
    function: g
    status: implemented
"#,
        );
        let report_both = audit_binding(&[("test.yaml", &contract)], &both_impl);
        assert_eq!(report_both.implemented, 2);
        assert_eq!(report_both.total_obligations, 3);
        assert_eq!(report_both.covered_obligations, 4);
        assert!(report_both.violations.is_empty());

        let one_partial = parse_test_binding(
            r#"
version: "1.0.0"
target_crate: test
bindings:
  - contract: test.yaml
    equation: f
    module_path: "test::f"
    function: f
    status: implemented
  - contract: test.yaml
    equation: g
    module_path: "test::g"
    function: g
    status: partial
"#,
        );
        let report_one = audit_binding(&[("test.yaml", &contract)], &one_partial);
        assert_eq!(report_one.implemented, 1);
        assert_eq!(report_one.partial, 1);
        assert_eq!(report_one.covered_obligations, 2);
        assert_eq!(count_rule(&report_one.violations, "BIND-002"), 1);
    }

    #[test]
    fn binding_audit_unbound_kernel_only_entry_is_bind_001() {
        let contract = parse_test_contract(
            r#"
metadata:
  version: "1.0.0"
  description: "Kernel binding separation"
  references: ["Paper"]
equations:
  f:
    formula: "f(x) = x"
proof_obligations:
  - type: invariant
    property: "finite"
"#,
        );
        let kernel_only = parse_test_binding(
            r#"
version: "1.0.0"
target_crate: test
bindings:
  - contract: test.yaml
    equation: f
    module_path: "test::cuda::f"
    function: f_kernel
    status: implemented
    kernel: true
"#,
        );
        let report_unbound = audit_binding(&[("test.yaml", &contract)], &kernel_only);
        assert_eq!(report_unbound.bound_equations, 0);
        assert_eq!(report_unbound.implemented, 0);
        assert_eq!(report_unbound.covered_obligations, 0);
        assert_eq!(report_unbound.violations.len(), 1);
        assert_eq!(report_unbound.violations[0].rule, "BIND-001");
        assert_eq!(report_unbound.violations[0].severity, Severity::Error);
        assert_eq!(
            report_unbound.violations[0].location.as_deref(),
            Some("test.yaml.equations.f")
        );

        let kernel_plus_ref = parse_test_binding(
            r#"
version: "1.0.0"
target_crate: test
bindings:
  - contract: test.yaml
    equation: f
    module_path: "test::cuda::f"
    function: f_kernel
    status: not_implemented
    kernel: true
  - contract: test.yaml
    equation: f
    module_path: "test::cpu::f"
    function: f_cpu
    status: implemented
"#,
        );
        let report_bound = audit_binding(&[("test.yaml", &contract)], &kernel_plus_ref);
        assert_eq!(report_bound.bound_equations, 1);
        assert_eq!(report_bound.implemented, 1);
        assert_eq!(report_bound.covered_obligations, 1);
        assert!(report_bound.violations.is_empty());
    }

    #[test]
    fn binding_audit_normalizes_contract_extensions() {
        let make_contract = |eq: &str| {
            parse_test_contract(&format!(
                r#"
metadata:
  version: "1.0.0"
  description: "Extension normalization"
  references: ["Paper"]
equations:
  {eq}:
    formula: "{eq}(x) = x"
"#
            ))
        };
        let c1 = make_contract("a");
        let c2 = make_contract("b");
        let c3 = make_contract("c");
        let binding = parse_test_binding(
            r#"
version: "1.0.0"
target_crate: test
bindings:
  - contract: alpha-v1.yaml
    equation: a
    status: implemented
  - contract: beta-v1
    equation: b
    status: implemented
  - contract: gamma-v1.yaml
    equation: c
    status: implemented
"#,
        );
        let report = audit_binding(
            &[("alpha-v1", &c1), ("beta-v1.yaml", &c2), ("gamma-v1.yml", &c3)],
            &binding,
        );
        assert_eq!(report.total_equations, 3);
        assert_eq!(report.bound_equations, 3);
        assert_eq!(report.implemented, 3);
        assert!(report.violations.is_empty());
    }

    #[test]
    fn binding_audit_empty_contracts_and_equationless_contract() {
        let binding = parse_test_binding(
            r#"
version: "1.0.0"
target_crate: test
bindings:
  - contract: other.yaml
    equation: unused
    status: not_implemented
"#,
        );
        let empty_report = audit_binding(&[], &binding);
        assert_eq!(empty_report.total_equations, 0);
        assert_eq!(empty_report.bound_equations, 0);
        assert_eq!(empty_report.total_obligations, 0);
        assert!(empty_report.violations.is_empty());

        let equationless = parse_test_contract(
            r#"
metadata:
  version: "1.0.0"
  kind: registry
  description: "No equations"
  references: ["Paper"]
proof_obligations:
  - type: invariant
    property: "p1"
  - type: bound
    property: "p2"
"#,
        );
        let report = audit_binding(&[("reg.yaml", &equationless)], &binding);
        assert_eq!(report.total_equations, 0);
        assert_eq!(report.bound_equations, 0);
        assert_eq!(report.total_obligations, 2);
        assert_eq!(report.covered_obligations, 0);
        assert!(report.violations.is_empty());
    }

    #[test]
    fn binding_parse_rejects_malformed_status() {
        for bad_status in ["broken", "IMPLEMENTED", "wip", "\"\""] {
            let yaml = format!(
                r#"
version: "1.0.0"
target_crate: test
bindings:
  - contract: test.yaml
    equation: f
    status: {bad_status}
"#
            );
            let err = crate::binding::parse_binding_str(&yaml);
            assert!(
                matches!(err, Err(crate::error::ContractError::Yaml(_))),
                "Expected YAML parse error for malformed status {bad_status}, got: {err:?}"
            );
        }
    }

    #[test]
    fn binding_audit_planted_broken_bindings_deterministic_defect_counts() {
        let c1 = parse_test_contract(
            r#"
metadata:
  version: "1.0.0"
  description: "Planted defects 1"
  references: ["Paper"]
equations:
  eq_impl:
    formula: "f1(x) = x"
  eq_partial:
    formula: "f2(x) = x"
  eq_unimpl:
    formula: "f3(x) = x"
proof_obligations:
  - type: invariant
    property: "scalar invariant"
    applies_to: scalar
  - type: equivalence
    property: "simd equivalence"
    applies_to: simd
"#,
        );
        let c2 = parse_test_contract(
            r#"
metadata:
  version: "1.0.0"
  description: "Planted defects 2"
  references: ["Paper"]
equations:
  eq_pending:
    formula: "g1(x) = x"
  eq_missing:
    formula: "g2(x) = x"
proof_obligations:
  - type: bound
    property: "bounded output"
"#,
        );
        let binding = parse_test_binding(
            r#"
version: "1.0.0"
target_crate: test
bindings:
  - contract: c1.yaml
    equation: eq_impl
    module_path: "test::f1"
    function: f1
    status: implemented
  - contract: c1.yaml
    equation: eq_partial
    module_path: "test::f2"
    function: f2
    status: partial
  - contract: c1.yaml
    equation: eq_unimpl
    status: not_implemented
  - contract: c2.yaml
    equation: eq_pending
    status: pending
  - contract: c2.yaml
    equation: eq_missing
    module_path: "test::cuda::g2"
    function: g2_kernel
    status: implemented
    kernel: true
  - contract: c2.yaml
    equation: ghost_eq
    status: not_implemented
"#,
        );

        let r1 = audit_binding(&[("c1.yaml", &c1), ("c2.yaml", &c2)], &binding);
        let r2 = audit_binding(&[("c1.yaml", &c1), ("c2.yaml", &c2)], &binding);

        assert_eq!(r1.total_equations, 5);
        assert_eq!(r1.bound_equations, 4);
        assert_eq!(r1.implemented, 1);
        assert_eq!(r1.partial, 1);
        assert_eq!(r1.not_implemented, 2);
        assert_eq!(r1.total_obligations, 3);
        assert_eq!(r1.covered_obligations, 1);
        assert_eq!(r1.violations.len(), 4);
        assert_eq!(count_rule(&r1.violations, "BIND-001"), 1);
        assert_eq!(count_rule(&r1.violations, "BIND-002"), 1);
        assert_eq!(count_rule(&r1.violations, "BIND-003"), 1);
        assert_eq!(count_rule(&r1.violations, "BIND-004"), 1);
        assert_eq!(
            r1.violations
                .iter()
                .filter(|v| v.severity == Severity::Error)
                .count(),
            1
        );
        assert_eq!(
            r1.violations
                .iter()
                .filter(|v| v.severity == Severity::Warning)
                .count(),
            3
        );

        let sig1: Vec<(&str, Severity, Option<&str>)> = r1
            .violations
            .iter()
            .map(|v| (v.rule.as_str(), v.severity, v.location.as_deref()))
            .collect();
        let sig2: Vec<(&str, Severity, Option<&str>)> = r2
            .violations
            .iter()
            .map(|v| (v.rule.as_str(), v.severity, v.location.as_deref()))
            .collect();
        assert_eq!(sig1, sig2);
    }
