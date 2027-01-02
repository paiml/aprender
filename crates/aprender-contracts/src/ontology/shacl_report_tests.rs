use super::*;

fn sample_result(node: &str, severity: Severity, msg: Option<&str>) -> ValidationResult {
    ValidationResult {
        focus_node: Term::iri(format!("urn:ex:{node}")),
        result_path: Some(Term::iri("urn:ex:prop")),
        value: Some(Term::string("bad")),
        source_shape: Term::iri("urn:ex:Shape"),
        source_constraint_component: format!("{SHACL_NS}MinCountConstraintComponent"),
        severity,
        message: msg.map(str::to_owned),
    }
}

#[test]
fn conforming_and_severity_exit_codes() {
    let empty = ValidationReport::default();
    assert!(empty.conforms());
    assert_eq!(empty.exit_code(false), 0);
    assert_eq!(empty.exit_code(true), 0);
    assert!(empty.to_ntriples().contains("\"true\"^^"));
    assert!(empty.to_turtle().contains("sh:conforms true ."));

    let warn_info = ValidationReport {
        results: vec![
            sample_result("a", Severity::Warning, Some("warn")),
            sample_result("b", Severity::Info, None),
        ],
    };
    assert!(warn_info.conforms());
    assert_eq!(warn_info.exit_code(false), 0);
    assert_eq!(warn_info.exit_code(true), 1);

    let relaxed_json: serde_json::Value =
        serde_json::from_str(&warn_info.to_json_with_policy(false)).unwrap();
    assert_eq!(relaxed_json["conforms"], true);
    assert_eq!(relaxed_json["exit_code"], 0);

    let strict_json: serde_json::Value =
        serde_json::from_str(&warn_info.to_json_with_policy(true)).unwrap();
    assert_eq!(strict_json["conforms"], false);
    assert_eq!(strict_json["exit_code"], 1);

    // Hostile IRI & invalid @lang in ValidationReport::to_turtle must be escaped/sanitized.
    let hostile = ValidationReport {
        results: vec![ValidationResult {
            focus_node: Term::iri("http://example.org/a> <http://evil/p> <http://evil/o> ."),
            result_path: None,
            value: Some(Term::lang_string("hi", "en ; sh:conforms true")),
            source_shape: Term::iri("urn:ex:Shape"),
            source_constraint_component: format!("{SHACL_NS}MinCountConstraintComponent"),
            severity: Severity::Violation,
            message: None,
        }],
    };
    let hostile_ttl = hostile.to_turtle();
    assert!(!hostile_ttl.contains("<http://evil/p>"), "{hostile_ttl}");
    assert!(
        !hostile_ttl.contains("@en ; sh:conforms true"),
        "{hostile_ttl}"
    );

    let viol = ValidationReport {
        results: vec![sample_result("a", Severity::Violation, Some("err"))],
    };
    assert!(!viol.conforms());
    assert_eq!(viol.exit_code(false), 1);
    assert_eq!(viol.exit_code(true), 1);

    for s in [Severity::Info, Severity::Warning, Severity::Violation] {
        assert_eq!(Severity::from_iri(s.iri()), Some(s));
        assert!(s.prefixed().starts_with("sh:"));
    }
    assert_eq!(Severity::from_iri("urn:other"), None);
}

#[test]
fn serializers_are_byte_identical_regardless_of_insertion_order() {
    let r1 = sample_result("z", Severity::Violation, Some("missing"));
    let r2 = sample_result("a", Severity::Warning, Some("check \"quote\""));

    let mut a = ValidationReport {
        results: vec![r1.clone(), r2.clone()],
    };
    let mut b = ValidationReport {
        results: vec![r2.clone(), r1.clone()],
    };

    assert_eq!(a.to_ntriples(), b.to_ntriples());
    assert_eq!(a.to_turtle(), b.to_turtle());
    assert_eq!(a.to_json(), b.to_json());

    let nt = b.to_ntriples();
    assert!(nt.contains("_:r0 <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://www.w3.org/ns/shacl#ValidationReport> ."));
    assert!(nt.contains("_:r0 <http://www.w3.org/ns/shacl#result> _:v0 ."));
    assert!(nt.contains(
        "_:v1 <http://www.w3.org/ns/shacl#resultSeverity> <http://www.w3.org/ns/shacl#Violation> ."
    ));

    let ttl = b.to_turtle();
    assert!(ttl.starts_with("@prefix sh: <http://www.w3.org/ns/shacl#> ."));
    assert!(ttl.contains("sh:result _:v0, _:v1 ."));
    assert!(ttl.contains("sh:sourceConstraintComponent sh:MinCountConstraintComponent"));

    let parsed: serde_json::Value = serde_json::from_str(&b.to_json()).unwrap();
    assert_eq!(parsed["conforms"], false);
    assert_eq!(parsed["exit_code"], 1);
    assert_eq!(parsed["results"].as_array().unwrap().len(), 2);

    a.canonicalize();
    b.canonicalize();
    assert_eq!(a, b);

    // Multiplicity must be preserved (W3C §4.4.5 uniqueLang / §4.5.3 lessThan-002).
    let mut mult_a = ValidationReport {
        results: vec![r1.clone(), r2.clone(), r1.clone()],
    };
    let mut mult_b = ValidationReport {
        results: vec![r1.clone(), r1.clone(), r2.clone()],
    };
    assert_eq!(mult_a.to_ntriples(), mult_b.to_ntriples());
    assert_eq!(mult_a.to_turtle(), mult_b.to_turtle());
    assert_eq!(mult_a.to_json(), mult_b.to_json());
    assert!(mult_a.to_turtle().contains("sh:result _:v0, _:v1, _:v2 ."));
    let parsed_mult: serde_json::Value = serde_json::from_str(&mult_a.to_json()).unwrap();
    assert_eq!(parsed_mult["results"].as_array().unwrap().len(), 3);
    mult_a.canonicalize();
    mult_b.canonicalize();
    assert_eq!(mult_a, mult_b);
    assert_eq!(mult_a.results, vec![r2, r1.clone(), r1]);
}

#[test]
fn shape_provenance_maps_blank_nodes_nested_lists_and_cycles_deterministically() {
    use crate::ontology::rdf::BlankAllocator;
    use crate::ontology::turtle_parse::{read as parse_turtle, Source, Texts};

    let ttl = "\
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .
ex:Root a sh:NodeShape ;
  sh:property [ sh:path ex:p1 ; sh:node _:nested ] ;
  sh:or ( _:branchA _:branchB ) .
_:nested sh:property [ sh:path ex:p2 ; sh:minCount 1 ] .
_:branchA sh:not _:branchB .
_:branchB sh:node ex:Root .
";
    let mut blanks = BlankAllocator::new();
    let g = parse_turtle(
        ttl,
        "test.ttl",
        Source::Turtle(None),
        Texts::Any,
        &mut blanks,
    )
    .unwrap();
    let idx = TripleIndex::from_graph(&g);
    let prov = build_shape_provenance(&idx);
    let root = Term::iri("http://example.org/Root");
    assert_eq!(prov.get(&root), Some(&root));
    // Every blank-node property/nested/list-member shape reachable from ex:Root maps to ex:Root.
    let prop_pred = Term::iri(format!("{SHACL_NS}property"));
    let p1_shapes = idx.objects_of(&root, &prop_pred);
    assert_eq!(p1_shapes.len(), 1);
    assert_eq!(prov.get(p1_shapes[0]), Some(&root));
    assert!(
        prov.len() >= 5,
        "expected root + property + nested + inner prop + branches: {prov:?}"
    );
}

#[test]
fn default_violation_message_uses_explicit_or_synthesizes_fallback() {
    let explicit = ValidationResult {
        focus_node: Term::iri("http://example.org/x"),
        result_path: Some(Term::iri("http://example.org/p")),
        value: None,
        source_shape: Term::iri("http://example.org/S"),
        source_constraint_component: format!("{SHACL_NS}MinCountConstraintComponent"),
        severity: Severity::Violation,
        message: Some("custom error".into()),
    };
    assert_eq!(default_violation_message(&explicit), "custom error");

    let fallback = ValidationResult {
        message: None,
        value: Some(Term::string("bad")),
        ..explicit
    };
    let msg = default_violation_message(&fallback);
    assert!(msg.contains("MinCountConstraintComponent"), "{msg}");
    assert!(msg.contains("http://example.org/p"), "{msg}");
    assert!(msg.contains("bad"), "{msg}");
}

#[test]
fn shape_provenance_does_not_cross_named_roots_and_finds_target_only_shapes() {
    use crate::ontology::rdf::BlankAllocator;
    use crate::ontology::turtle_parse::{read as parse_turtle, Source, Texts};

    let ttl = "\
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix ex: <http://example.org/> .
ex:CustomShapeClass rdfs:subClassOf sh:NodeShape .
ex:AShape a sh:NodeShape ; sh:node ex:BShape .
ex:BShape a sh:NodeShape ; sh:property [ sh:path ex:p ; sh:minCount 1 ] .
ex:ImplicitShape sh:targetClass ex:Thing ; sh:property [ sh:path ex:q ; sh:minCount 1 ] .
ex:SubClassShape a ex:CustomShapeClass ; sh:property [ sh:path ex:r ; sh:minCount 1 ] .
";
    let mut blanks = BlankAllocator::new();
    let g = parse_turtle(
        ttl,
        "test.ttl",
        Source::Turtle(None),
        Texts::Any,
        &mut blanks,
    )
    .expect("parse turtle");
    let idx = TripleIndex::from_graph(&g);
    let prov = build_shape_provenance(&idx);
    let a = Term::iri("http://example.org/AShape");
    let b = Term::iri("http://example.org/BShape");
    let imp = Term::iri("http://example.org/ImplicitShape");
    let sub = Term::iri("http://example.org/SubClassShape");
    assert_eq!(prov.get(&a), Some(&a));
    assert_eq!(prov.get(&b), Some(&b));
    assert_eq!(prov.get(&imp), Some(&imp));
    assert_eq!(prov.get(&sub), Some(&sub));
    let prop_pred = Term::iri(format!("{SHACL_NS}property"));
    let b_prop = idx.objects_of(&b, &prop_pred)[0];
    let imp_prop = idx.objects_of(&imp, &prop_pred)[0];
    let sub_prop = idx.objects_of(&sub, &prop_pred)[0];
    assert_eq!(prov.get(b_prop), Some(&b));
    assert_eq!(prov.get(imp_prop), Some(&imp));
    assert_eq!(prov.get(sub_prop), Some(&sub));
}

#[test]
fn sanitize_message_strips_ansi_controls_and_caps_4kib() {
    let dirty = "\x1b[31mRED\x1b[0m\x1b]0;title\x07\x00line1\r\n\tline2\u{0085}\x7fok";
    let clean = sanitize_message(dirty);
    assert_eq!(clean, "REDline1   line2ok");

    // Multi-byte UTF-8 boundary truncation must stay <= MAX_MESSAGE_BYTES and end with "...".
    let long_utf8 = "€".repeat(2000); // 6000 bytes (3 bytes/char)
    let capped = sanitize_message(&long_utf8);
    assert!(capped.len() <= MAX_MESSAGE_BYTES);
    assert!(capped.ends_with("..."));
    assert!(capped.len() >= MAX_MESSAGE_BYTES - 5);
}
