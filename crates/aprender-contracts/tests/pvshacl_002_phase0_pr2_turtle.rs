//! PVSHACL-002 Phase 0 PR-2: Popperian tests for lossless `shapes::to_turtle` (#4837),
//! IRI `sh:in`, `sh:Info`, `Logic` fields, `ont:allowEmpty`/`ont:resolves`, and round-trip
//! parsing through `parse_rdf_shapes` + `validate_shacl_full`.

use provable_contracts::ontology::index::TripleIndex;
use provable_contracts::ontology::rdf::{ont, BlankAllocator, Graph, Term, RDF_TYPE};
use provable_contracts::ontology::shacl_parse_rdf::parse_rdf_shapes;
use provable_contracts::ontology::shacl_sparql_eval::validate_shacl_full;
use provable_contracts::ontology::shapes::{
    parse_shape_with, to_turtle, InEntry, NodeShape, PropertyShape, Severity, TargetMap,
    XSD_STRING_IRI,
};
use provable_contracts::ontology::shapes_logic::Logic;
use provable_contracts::ontology::turtle_parse::{read as parse_turtle, Source, Texts};

fn pv_map() -> TargetMap {
    TargetMap::from([("pv-contract".to_string(), "ont:Contract".to_string())])
}

fn parse_ttl_index(ttl: &str) -> TripleIndex {
    let mut blanks = BlankAllocator::new();
    let g = parse_turtle(
        ttl,
        "test.ttl",
        Source::Turtle(None),
        Texts::Any,
        &mut blanks,
    )
    .expect("exported Turtle must parse cleanly");
    TripleIndex::from_graph(&g)
}

/// #4837: YAML `closed: true` (`!logic.strict`) must emit `rdf:type` in `sh:ignoredProperties`
/// so standard W3C SHACL processors do not flag `rdf:type` as an undeclared closed-shape predicate.
#[test]
fn closed_yaml_shape_emits_rdf_type_in_ignored_properties_and_conforms_in_w3c_engine() {
    let yaml = "\
entity: {type: pv-contract}
shape:
  closed: true
  properties:
    - {path: ont:id, minCount: 1, maxCount: 1}
";
    let doc: serde_yaml::Value = serde_yaml::from_str(yaml).expect("test");
    let shape = parse_shape_with("closed_4837", &doc, &pv_map())
        .expect("test")
        .expect("test");
    let ttl = to_turtle(&[shape]);
    assert!(
        ttl.contains(&format!("sh:ignoredProperties ( <{RDF_TYPE}> ) ;")),
        "expected rdf:type in sh:ignoredProperties:\n{ttl}"
    );

    let shapes_idx = parse_ttl_index(&ttl);
    let mut data = Graph::new();
    let focus = "https://ont.paiml.dev/v1alpha1/contract/c1";
    data.insert(focus, RDF_TYPE, Term::iri(ont("Contract")));
    data.insert(focus, ont("id"), Term::string("c1"));
    let data_idx = TripleIndex::from_graph(&data);

    let report = validate_shacl_full(&data_idx, &shapes_idx).expect("validate_shacl_full succeeds");
    assert!(
        report.conforms(),
        "conforming closed-shape focus node with rdf:type must not violate W3C engine: {:?}",
        report.results
    );

    // Negative control: adding an undeclared predicate must still fail closed.
    data.insert(focus, ont("rogue"), Term::string("nope"));
    let bad_idx = TripleIndex::from_graph(&data);
    let bad_report = validate_shacl_full(&bad_idx, &shapes_idx).expect("test");
    assert!(
        !bad_report.conforms(),
        "undeclared predicate must fail sh:closed"
    );
}

/// IRI entries in `sh:in` must emit `<IRI>`, matching `sh:hasValue`, rather than string literals.
#[test]
fn sh_in_emits_iri_terms_and_literals_losslessly() {
    let yaml = "\
entity: {type: pv-contract}
shape:
  properties:
    - {path: ont:status, in: ['ont:Green', 'ont:Yellow', plain_word]}
";
    let doc: serde_yaml::Value = serde_yaml::from_str(yaml).expect("test");
    let shape = parse_shape_with("in_iri", &doc, &pv_map())
        .expect("test")
        .expect("test");
    let ttl = to_turtle(&[shape]);
    assert!(
        ttl.contains(&format!(
            "sh:in ( <{}> <{}> \"plain_word\" ) ;",
            ont("Green"),
            ont("Yellow")
        )),
        "expected IRI terms in sh:in:\n{ttl}"
    );
    let shapes_idx = parse_ttl_index(&ttl);
    let parsed = parse_rdf_shapes(&shapes_idx).expect("parse_rdf_shapes succeeds");
    assert!(!parsed.shapes.is_empty());
}

/// Lossless emission of `sh:Info`, `ont:allowEmpty`, `ont:resolves`, and `Logic` (`sh:and`,
/// `sh:xone`, `sh:disjoint`, `sh:message`, `sh:severity`) without duplicate nested shape blocks.
#[test]
fn lossless_to_turtle_emits_info_logic_and_ont_metadata_without_duplicates() {
    let branch = NodeShape {
        id: "shared_branch".into(),
        target_class: String::new(),
        target_subjects_of: None,
        closed: false,
        ignored_properties: Vec::new(),
        properties: Vec::new(),
        or: Vec::new(),
        not: None,
        allow_empty: None,
        logic: Logic::default(),
    };
    let prop = PropertyShape {
        path: ont("code"),
        min_count: Some(1),
        max_count: None,
        datatype: None,
        class: None,
        node_kind: None,
        r#in: Some(vec![InEntry {
            lexical: "ont:Ok".into(),
            datatype: XSD_STRING_IRI.into(),
            lang: None,
        }]),
        pattern: None,
        min_length: None,
        max_length: None,
        node: None,
        less_than: None,
        less_than_or_equals: None,
        equals: None,
        flags: None,
        has_value: None,
        qualified: None,
        min_inclusive: None,
        max_inclusive: None,
        min_exclusive: None,
        max_exclusive: None,
        resolves: Some("receipt".into()),
        severity: Severity::Info,
        logic: Logic {
            disjoint: vec![ont("other")],
            message: Some("custom \"info\"\tmsg".into()),
            ..Logic::default()
        },
    };
    let root = NodeShape {
        id: "lossless_root".into(),
        target_class: ont("Contract"),
        target_subjects_of: None,
        closed: false,
        ignored_properties: Vec::new(),
        properties: vec![prop],
        or: Vec::new(),
        not: None,
        allow_empty: Some("empty by design".into()),
        logic: Logic {
            and: vec![vec![branch.clone()]],
            xone: vec![vec![branch]],
            severity: Some(Severity::Info),
            message: Some("root note".into()),
            ..Logic::default()
        },
    };

    let ttl = to_turtle(&[root]);
    assert!(ttl.contains("sh:severity sh:Info ;"), "{ttl}");
    assert!(
        ttl.contains("ont:allowEmpty \"empty by design\" ;"),
        "{ttl}"
    );
    assert!(ttl.contains("ont:resolves \"receipt\" ;"), "{ttl}");
    assert!(
        ttl.contains("sh:disjoint <https://ont.paiml.dev/v1alpha1/other> ;"),
        "{ttl}"
    );
    assert!(
        ttl.contains("sh:message \"custom \\\"info\\\"\\tmsg\" ;"),
        "{ttl}"
    );
    assert!(ttl.contains("sh:message \"root note\" ;"), "{ttl}");
    assert!(
        ttl.contains("sh:and ( <https://ont.paiml.dev/v1alpha1/shape/shared_branch> ) ;"),
        "{ttl}"
    );
    assert!(
        ttl.contains("sh:xone ( <https://ont.paiml.dev/v1alpha1/shape/shared_branch> ) ;"),
        "{ttl}"
    );
    // Shared child shape must be emitted exactly once.
    let shared_decl = "<https://ont.paiml.dev/v1alpha1/shape/shared_branch> a sh:NodeShape ;";
    assert_eq!(ttl.matches(shared_decl).count(), 1, "{ttl}");

    // Must parse cleanly back into RdfShapeGraph with zero errors.
    let idx = parse_ttl_index(&ttl);
    let parsed = parse_rdf_shapes(&idx).expect("round-trip parse_rdf_shapes must succeed");
    assert!(parsed.shapes.len() >= 2);
}

/// R1 Defects 1, 2, 3: strict RDF IRI `sh:in` (datatype="") emits `<IRI>`, strict `xsd:string`
/// starting with `http://` stays a quoted literal, `\n` in `sh:pattern` is escaped, and two
/// properties on the same NodeShape with `not:` do not collide on child shape IRIs.
#[test]
fn strict_in_entries_multiline_pattern_and_distinct_property_logic_ids() {
    let mut prop = PropertyShape {
        path: ont("href"),
        min_count: None,
        max_count: None,
        datatype: None,
        class: None,
        node_kind: None,
        r#in: Some(vec![
            InEntry {
                lexical: "http://example.org/RealIri".into(),
                datatype: String::new(),
                lang: None,
            },
            InEntry {
                lexical: "http://example.org/StringLiteral".into(),
                datatype: XSD_STRING_IRI.into(),
                lang: None,
            },
        ]),
        pattern: Some((
            "line1\nline2".into(),
            regex::Regex::new("line1\nline2").expect("re"),
        )),
        min_length: None,
        max_length: None,
        node: None,
        less_than: None,
        less_than_or_equals: None,
        equals: None,
        flags: None,
        has_value: None,
        qualified: None,
        min_inclusive: None,
        max_inclusive: None,
        min_exclusive: None,
        max_exclusive: None,
        resolves: None,
        severity: Severity::Violation,
        logic: Logic {
            strict: true,
            ..Logic::default()
        },
    };
    prop.has_value = Some(InEntry {
        lexical: "http://example.org/StrictStr".into(),
        datatype: XSD_STRING_IRI.into(),
        lang: None,
    });
    let root = NodeShape {
        id: "strict_roundtrip".into(),
        target_class: ont("Contract"),
        target_subjects_of: None,
        closed: false,
        ignored_properties: Vec::new(),
        properties: vec![prop],
        or: Vec::new(),
        not: None,
        allow_empty: None,
        logic: Logic {
            strict: true,
            ..Logic::default()
        },
    };
    let ttl = to_turtle(&[root]);
    assert!(
        ttl.contains(
            "sh:in ( <http://example.org/RealIri> \"http://example.org/StringLiteral\" ) ;"
        ),
        "{ttl}"
    );
    assert!(
        ttl.contains("sh:hasValue \"http://example.org/StrictStr\" ;"),
        "{ttl}"
    );
    assert!(ttl.contains("sh:pattern \"line1\\nline2\" ;"), "{ttl}");
    let _ = parse_ttl_index(&ttl);

    // Sequence-path and duplicate-path properties with `not:` must get IRI-safe, distinct child IRIs.
    let yaml = "\
entity: {type: pv-contract}
shape:
  properties:
    - {path: [ont:a, ont:b], not: {in: [bad_a]}}
    - {path: [ont:a, ont:b], not: {in: [bad_b]}}
";
    let doc: serde_yaml::Value = serde_yaml::from_str(yaml).expect("yaml");
    let shape = parse_shape_with("two_not", &doc, &pv_map())
        .expect("parse")
        .expect("shape");
    let ttl2 = to_turtle(&[shape]);
    assert!(ttl2.contains("\"bad_a\""), "{ttl2}");
    assert!(ttl2.contains("\"bad_b\""), "{ttl2}");
    let _ = parse_ttl_index(&ttl2);
}
