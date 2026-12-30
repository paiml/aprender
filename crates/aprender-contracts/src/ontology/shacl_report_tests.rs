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

    let a = ValidationReport {
        results: vec![r1.clone(), r2.clone(), r1.clone()],
    };
    let mut b = ValidationReport {
        results: vec![r2, r1],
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

    let mut dup = a;
    dup.canonicalize();
    b.canonicalize();
    assert_eq!(dup, b);
}
