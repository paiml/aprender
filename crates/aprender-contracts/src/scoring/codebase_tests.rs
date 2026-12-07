use super::*;

fn load_contracts_and_binding() -> &'static (Vec<(String, Contract)>, BindingRegistry) {
    static CACHE: std::sync::LazyLock<(Vec<(String, Contract)>, BindingRegistry)> =
        std::sync::LazyLock::new(|| {
            let _guard = crate::lint::full_repo_gate_lock();
            let binding_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../contracts/aprender/binding.yaml");
            let content = std::fs::read_to_string(binding_path).unwrap();
            let binding: BindingRegistry = serde_yaml::from_str(&content).unwrap();

            let contracts_dir =
                std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../contracts");
            let mut parsed = Vec::new();
            for entry in std::fs::read_dir(contracts_dir).unwrap().flatten() {
                let p = entry.path();
                if p.extension().and_then(|x| x.to_str()) != Some("yaml") {
                    continue;
                }
                let Ok(c) = crate::schema::parse_contract(&p) else {
                    continue;
                };
                // Binding uses filename WITH .yaml extension as the stem
                let stem = p.file_name().unwrap().to_str().unwrap().to_string();
                parsed.push((stem, c));
            }
            (parsed, binding)
        });
    &CACHE
}

#[test]
fn score_codebase_with_binding() {
    let (parsed, binding) = load_contracts_and_binding();
    let contracts: Vec<_> = parsed.iter().map(|(s, c)| (s.clone(), c)).collect();
    let score = score_codebase(&contracts, binding);
    assert!(score.contract_coverage.unwrap_or(-1.0) > 0.0);
    assert!(score.binding_completeness.unwrap_or(-1.0) > 0.0);
    assert!(score.composite > 0.10, "composite={}", score.composite);
}

#[test]
fn codebase_display_format() {
    let score = CodebaseScore {
        path: "test".into(),
        contract_coverage: Some(0.5),
        binding_completeness: Some(0.8),
        mean_contract_score: Some(0.6),
        proof_depth_dist: Some(0.4),
        drift: Some(1.0),
        reverse_coverage: None,
        mutation_testing: Some(1.0),
        ci_pipeline_depth: Some(1.0),
        proof_freshness: Some(1.0),
        defect_patterns: Some(1.0),
        composite: 0.6,
        grade: Grade::C,
        top_gaps: vec![ScoringGap {
            contract: "softmax".into(),
            dimension: "kani".into(),
            current: 0.3,
            target: 1.0,
            impact: 4.0,
            action: "Write #[kani::proof] harnesses".into(),
        }],
    };
    let text = score.to_string();
    assert!(text.contains("Grade C") && text.contains("Not measured: reverse_coverage"));
    assert!(text.contains("softmax"));
    assert!(text.contains("kani::proof"));
}

#[test]
fn empty_binding_scores_low() {
    let binding = BindingRegistry {
        version: "1.0.0".into(),
        target_crate: "test".into(),
        critical_path: vec![],
        bindings: Vec::new(),
    };
    let score = score_codebase(&[], &binding);
    assert!(score.contract_coverage.unwrap_or(-1.0).abs() < f64::EPSILON);
    assert!((score.composite - 0.20).abs() < f64::EPSILON); // only drift=1.0 * 0.20
    assert_eq!(score.grade, Grade::F);
}

#[test]
fn gap_actions_are_populated() {
    let (parsed, binding) = load_contracts_and_binding();
    let contracts: Vec<_> = parsed.iter().map(|(s, c)| (s.clone(), c)).collect();
    let score = score_codebase(&contracts, binding);
    for gap in &score.top_gaps {
        assert!(!gap.action.is_empty(), "Gap action should not be empty");
        assert!(gap.impact > 0.0, "Gap impact should be positive");
    }
}

#[test]
fn pagerank_weighted_gaps_differ() {
    let (parsed, binding) = load_contracts_and_binding();
    let contracts: Vec<_> = parsed.iter().map(|(s, c)| (s.clone(), c)).collect();

    let without_pr = score_codebase(&contracts, binding);

    // Build a synthetic pagerank map where one contract has high pagerank
    let mut pr = HashMap::new();
    for (stem, _) in &contracts {
        pr.insert(stem.clone(), 0.01);
    }
    // Give softmax-kernel-v1.yaml a very high pagerank
    pr.insert("softmax-kernel-v1.yaml".into(), 0.50);

    let with_pr = score_codebase_with_pagerank(&contracts, binding, Some(&pr));

    // The dimensions should still be the same regardless of pagerank
    assert!((without_pr.composite - with_pr.composite).abs() < f64::EPSILON);
}

#[test]
fn dependency_fanout_fallback() {
    let rev_deps: HashMap<&str, usize> = HashMap::new();
    let f = super::dependency_fanout("unknown", None, &rev_deps);
    assert!(
        (f - 1.0).abs() < 1e-9,
        "Unknown contract should have fanout 1.0"
    );

    let mut rev_deps2: HashMap<&str, usize> = HashMap::new();
    rev_deps2.insert("known", 5);
    let f2 = super::dependency_fanout("known", None, &rev_deps2);
    assert!((f2 - 6.0).abs() < 1e-9, "5 reverse deps + 1 = 6.0");
}

#[test]
fn dependency_fanout_with_pagerank() {
    let mut pr = HashMap::new();
    pr.insert("low".to_string(), 0.01);
    pr.insert("high".to_string(), 0.10);
    let rev_deps: HashMap<&str, usize> = HashMap::new();

    let f_low = super::dependency_fanout("low", Some(&pr), &rev_deps);
    let f_high = super::dependency_fanout("high", Some(&pr), &rev_deps);
    assert!(f_high > f_low, "High pagerank should have higher fanout");
    assert!(f_low >= 1.0, "Min fanout should be 1.0");
    assert!(f_high <= 10.0, "Max fanout should be 10.0");
}

#[test]
fn drift_override_affects_composite() {
    let (parsed, binding) = load_contracts_and_binding();
    let contracts: Vec<_> = parsed.iter().map(|(s, c)| (s.clone(), c)).collect();

    let fresh = super::score_codebase_full(&contracts, binding, None, Some(1.0));
    let stale = super::score_codebase_full(&contracts, binding, None, Some(0.0));

    assert!((fresh.drift.unwrap_or(-1.0) - 1.0).abs() < 1e-9);
    assert!((stale.drift.unwrap_or(-1.0) - 0.0).abs() < 1e-9);
    // Drift weight is 0.20, so composite should differ by 0.15
    let diff = fresh.composite - stale.composite;
    assert!((diff - 0.20).abs() < 0.01, "diff={diff}");
}

#[test]
fn reverse_dep_counts() {
    let yaml = r#"
metadata:
  version: "1.0.0"
  description: "Test"
  depends_on: ["dep-v1.yaml"]
equations:
  f:
    formula: "f(x) = x"
"#;
    let contract = crate::schema::parse_contract_str(yaml).unwrap();
    let dep_yaml = r#"
metadata:
  version: "1.0.0"
  description: "Dep"
equations:
  g:
    formula: "g(x) = x"
"#;
    let dep_contract = crate::schema::parse_contract_str(dep_yaml).unwrap();
    let contracts = vec![
        ("test-v1.yaml".to_string(), &contract),
        ("dep-v1.yaml".to_string(), &dep_contract),
    ];
    let counts = super::compute_reverse_dep_counts(&contracts);
    assert_eq!(counts.get("dep-v1.yaml").copied().unwrap_or(0), 1);
    assert_eq!(counts.get("test-v1.yaml").copied().unwrap_or(0), 0);
}

#[test]
fn compute_gaps_falsification_and_binding() {
    // Contract with more obligations than falsification tests
    let yaml = r#"
metadata:
  version: "1.0.0"
  description: "Test"
equations:
  f:
    formula: "f(x) = x"
proof_obligations:
  - type: invariant
    property: "finite output"
  - type: bound
    property: "bounded error"
  - type: equivalence
    property: "matches reference"
falsification_tests:
  - id: FALSIFY-001
    rule: "finite"
    prediction: "finite"
    if_fails: "overflow"
kani_harnesses:
  - id: KANI-001
    obligation: OBL-001
    bound: 16
"#;
    let contract = crate::schema::parse_contract_str(yaml).unwrap();
    let binding = BindingRegistry {
        version: "1.0.0".into(),
        target_crate: "test".into(),
        critical_path: vec![],
        bindings: vec![
            crate::binding::KernelBinding {
                contract: "test-v1.yaml".into(),
                equation: "f".into(),
                status: ImplStatus::Partial,
                module_path: Some("test::f".into()),
                function: None,
                signature: None,
                notes: None,
                kernel: false,
            },
            crate::binding::KernelBinding {
                contract: "test-v1.yaml".into(),
                equation: "g".into(),
                status: ImplStatus::NotImplemented,
                module_path: Some("test::g".into()),
                function: None,
                signature: None,
                notes: None,
                kernel: false,
            },
        ],
    };

    let contracts = vec![("test-v1.yaml".to_string(), &contract)];
    let bound_stems: std::collections::BTreeSet<&str> =
        contracts.iter().map(|(s, _)| s.as_str()).collect();
    let gaps = super::compute_gaps(&contracts, &binding, &bound_stems, None);

    // Should have gaps for: kani_coverage, falsification_coverage, binding_partial, binding_coverage
    let dimensions: Vec<&str> = gaps.iter().map(|g| g.dimension.as_str()).collect();
    assert!(
        dimensions.contains(&"kani_coverage"),
        "Expected kani gap: {dimensions:?}"
    );
    assert!(
        dimensions.contains(&"falsification_coverage"),
        "Expected falsification gap: {dimensions:?}"
    );
    assert!(
        dimensions.contains(&"binding_partial"),
        "Expected partial binding gap: {dimensions:?}"
    );
    assert!(
        dimensions.contains(&"binding_coverage"),
        "Expected unimpl binding gap: {dimensions:?}"
    );
}

#[test]
fn proof_depth_is_exact_for_falsified_obligations_of_bound_contracts() {
    let yaml = r#"
metadata:
  version: "1.0.0"
  description: "Depth"
equations:
  f:
    formula: "f(x) = x"
proof_obligations:
  - type: invariant
    property: "one"
  - type: invariant
    property: "two"
falsification_tests:
  - id: FALSIFY-D-001
    rule: "r"
    prediction: "p"
    test: "t"
    if_fails: "f"
"#;
    let contract = crate::schema::parse_contract_str(yaml).expect("parses");
    let contracts = vec![
        ("bound.yaml".to_string(), &contract),
        ("unbound.yaml".to_string(), &contract),
    ];
    let bound: BTreeSet<&str> = ["bound.yaml"].into_iter().collect();
    // Per obligation: 0.1 (type system) + 0.3 (L2); no Kani, no Lean -> mean 0.4.
    let d = super::compute_proof_depth(&contracts, &bound);
    assert!((d - 0.4).abs() < 1e-9, "depth={d}");
    let none: BTreeSet<&str> = BTreeSet::new();
    assert!(super::compute_proof_depth(&contracts, &none).abs() < 1e-12);
}

/// Kills `+=` -> `-=` / `*=` on the Kani (L3) and Lean (L4) weights in `compute_proof_depth`:
/// with every level present the sum is exact and stays under the 1.0 cap.
#[test]
fn proof_depth_counts_kani_and_proved_lean_exactly() {
    let yaml = r#"
metadata:
  version: "1.0.0"
  description: "Depth L3/L4"
equations:
  f:
    formula: "f(x) = x"
proof_obligations:
  - type: invariant
    property: "one"
    lean:
      theorem: Depth.one
      module: ProvableContracts.Depth
      status: proved
  - type: invariant
    property: "two"
falsification_tests:
  - id: FALSIFY-D-002
    rule: "r"
    prediction: "p"
    test: "t"
    if_fails: "f"
kani_harnesses:
  - id: KANI-D-001
    obligation: OBL-001
    bound: 4
"#;
    let contract = crate::schema::parse_contract_str(yaml).expect("parses");
    let contracts = vec![("bound.yaml".to_string(), &contract)];
    let bound: BTreeSet<&str> = ["bound.yaml"].into_iter().collect();
    // (0.1 + 0.3 + 0.4 + 0.2) + (0.1 + 0.3 + 0.4) = 1.8 over 2 obligations -> 0.9.
    let d = super::compute_proof_depth(&contracts, &bound);
    assert!((d - 0.9).abs() < 1e-9, "depth={d}");
}

fn kb(contract: &str, function: Option<&str>, status: ImplStatus) -> crate::binding::KernelBinding {
    crate::binding::KernelBinding {
        contract: contract.into(),
        equation: "f".into(),
        status,
        module_path: None,
        function: function.map(Into::into),
        signature: None,
        notes: None,
        kernel: false,
    }
}

const BARE_CONTRACT: &str = r#"
metadata:
  version: "1.0.0"
  description: "Test"
equations:
  f:
    formula: "f(x) = x"
"#;

#[test]
fn critical_path_declared_scores_matched_fraction() {
    let contract = crate::schema::parse_contract_str(BARE_CONTRACT).expect("parses");
    let contracts = vec![("a-v1.yaml".to_string(), &contract)];
    let binding = BindingRegistry {
        version: "1.0.0".into(),
        target_crate: "t".into(),
        critical_path: vec!["fast_path".into(), "slow_path".into()],
        bindings: vec![
            kb(
                "a-v1.yaml",
                Some("t::fast_path_impl"),
                ImplStatus::Implemented,
            ),
            kb("missing-v1.yaml", None, ImplStatus::Partial),
        ],
    };
    let s = score_codebase_full(&contracts, &binding, None, None);
    // Only `fast_path` matches a binding function: 1 of 2 declared.
    assert!((s.binding_completeness.unwrap_or(-1.0) - 0.5).abs() < 1e-12);
    // 1 of 2 declared contracts resolves to a loaded contract.
    assert!((s.contract_coverage.unwrap_or(-1.0) - 0.5).abs() < 1e-12);
    assert!((s.drift.unwrap_or(-1.0) - 1.0).abs() < 1e-12);
    let expected = s.contract_coverage.unwrap_or(0.0) * 0.25
        + s.binding_completeness.unwrap_or(0.0) * 0.20
        + s.mean_contract_score.unwrap_or(0.0) * 0.20
        + s.proof_depth_dist.unwrap_or(0.0) * 0.15
        + s.drift.unwrap_or(0.0) * 0.20;
    assert!((s.composite - expected).abs() < 1e-12);
}

#[test]
fn empty_critical_path_falls_back_to_binding_completeness() {
    let contract = crate::schema::parse_contract_str(BARE_CONTRACT).expect("parses");
    let contracts = vec![("a-v1.yaml".to_string(), &contract)];
    let binding = BindingRegistry {
        version: "1.0.0".into(),
        target_crate: "t".into(),
        critical_path: vec![],
        bindings: vec![
            kb("a-v1.yaml", None, ImplStatus::Implemented),
            kb("a-v1.yaml", None, ImplStatus::Partial),
        ],
    };
    let s = score_codebase_full(&contracts, &binding, None, None);
    // (1.0 + 0.5) / 2 bindings; two bindings on one contract count once for CD1.
    assert!((s.binding_completeness.unwrap_or(-1.0) - 0.75).abs() < 1e-12);
    assert!((s.contract_coverage.unwrap_or(-1.0) - 1.0).abs() < 1e-12);
    // No bound obligations: depth is unmeasured, not a measured zero (#7912).
    assert!(s.proof_depth_dist.is_none());
}

#[test]
fn compute_gaps_sorted_by_impact_and_truncated_to_ten() {
    let yaml = r#"
metadata:
  version: "1.0.0"
  description: "Test"
equations:
  f:
    formula: "f(x) = x"
proof_obligations:
  - type: invariant
    property: "p"
"#;
    let contract = crate::schema::parse_contract_str(yaml).expect("parses");
    let stems: Vec<String> = (0..8).map(|i| format!("c{i}-v1.yaml")).collect();
    let contracts: Vec<_> = stems.iter().map(|s| (s.clone(), &contract)).collect();
    let binding = BindingRegistry {
        version: "1.0.0".into(),
        target_crate: "t".into(),
        critical_path: vec![],
        bindings: stems
            .iter()
            .map(|s| kb(s, None, ImplStatus::Implemented))
            .collect(),
    };
    let bound: BTreeSet<&str> = stems.iter().map(String::as_str).collect();
    let mut pr = HashMap::new();
    for (i, s) in stems.iter().enumerate() {
        pr.insert(s.clone(), i as f64);
    }
    // 8 contracts x (kani + falsification) = 16 gaps, capped at 10.
    let gaps = super::compute_gaps(&contracts, &binding, &bound, Some(&pr));
    assert_eq!(gaps.len(), 10);
    assert!(gaps.windows(2).all(|w| w[0].impact >= w[1].impact));
    // Highest pagerank (c7) => fanout 10.0, coverage 0 => impact 10.0.
    assert_eq!(gaps[0].contract, "c7-v1.yaml");
    assert!((gaps[0].impact - 10.0).abs() < 1e-9);
}
